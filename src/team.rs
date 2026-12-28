//! A team of the pool's threads that go through a token's layers together, as llama.cpp's threads
//! do: each takes parts of each product as soon as it is free, and they wait for one another at a
//! barrier, spinning, between one product and the next. With a row or a few, as in writing, a
//! product takes tens of microseconds, about as long as rayon took to hand it out and wait for the
//! last thread.
//!
//! Every member goes through the same parts and barriers in the same order: what the members do
//! cannot branch by member around them.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering::*};

/// What the members share.
struct Team {
    members: usize,
    /// The parts handed out so far: never back to zero, as each part goes where the last left it.
    tickets: AtomicUsize,
    arrived: AtomicUsize,
    round: AtomicUsize,
    /// Set by a member that failed: the others fail at their next barrier instead of waiting.
    broken: AtomicBool,
}

/// A member of the team, which one, and where the parts of its next share start.
pub(crate) struct Member<'a> {
    team: &'a Team,
    index: usize,
    next: Cell<usize>,
}

/// Breaks the team if its member's work ends in a panic.
struct Fail<'a>(&'a AtomicBool);

impl Drop for Fail<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Release);
        }
    }
}

/// `f` on every thread of the current pool at once, as a member each: what each gave, in the
/// threads' order. If a member fails, the others do at their next barrier, and so does this call.
pub(crate) fn team<R: Send>(f: impl Fn(&Member) -> R + Sync) -> Vec<R> {
    let members = rayon::current_num_threads();
    let t = Team {
        members,
        tickets: AtomicUsize::new(0),
        arrived: AtomicUsize::new(0),
        round: AtomicUsize::new(0),
        broken: AtomicBool::new(false),
    };
    rayon::broadcast(|ctx| {
        assert_eq!(ctx.num_threads(), members);
        let _fail = Fail(&t.broken);
        f(&Member { team: &t, index: ctx.index(), next: Cell::new(0) })
    })
}

impl Member<'_> {
    /// Parts `0..parts`, each to the first member free to take it: none of what follows starts
    /// before every member is done with them.
    pub(crate) fn share(&self, parts: usize, mut f: impl FnMut(usize)) {
        let first = self.next.get();
        loop {
            let t = self.team.tickets.fetch_add(1, Relaxed);
            assert!(t >= first, "a member left a share out");
            if t - first >= parts {
                break;
            }
            f(t - first);
        }
        // the parts, and one ticket too many for each member
        self.next.set(first + parts + self.team.members);
        self.wait();
    }

    pub(crate) fn members(&self) -> usize {
        self.team.members
    }

    /// Those of `0..n` that are this member's, always the same: s is of member s % members.
    pub(crate) fn mine(&self, n: usize) -> impl Iterator<Item = usize> + use<> {
        (self.index..n).step_by(self.team.members)
    }

    /// Waits for every member: spinning, and after a while giving the core away.
    pub(crate) fn wait(&self) {
        let t = self.team;
        let round = t.round.load(Acquire);
        if t.arrived.fetch_add(1, AcqRel) + 1 == t.members {
            t.arrived.store(0, Relaxed);
            t.round.store(round + 1, Release);
            return;
        }
        let mut spins = 0u32;
        while t.round.load(Acquire) == round {
            assert!(!t.broken.load(Acquire), "another member of the team failed");
            if spins < 1 << 14 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
    }
}

/// Floats that the members write in parts and read whole after a barrier: their bits, each
/// atomically, so that no member writes what another reads.
pub(crate) struct Slots(Vec<AtomicU32>);

impl Slots {
    pub(crate) fn new(n: usize) -> Slots {
        Slots((0..n).map(|_| AtomicU32::new(0)).collect())
    }
    /// `v` at `at`.
    pub(crate) fn put(&self, at: usize, v: &[f32]) {
        self.0[at..][..v.len()].iter().zip(v).for_each(|(s, v)| s.store(v.to_bits(), Relaxed));
    }
    /// `v`, which has a value of each of `rows` rows after another: each row's together, and `apart`
    /// from the one before, from `at`.
    pub(crate) fn put_rows(&self, at: usize, apart: usize, v: &[f32], rows: usize) {
        for (i, v) in v.chunks_exact(rows).enumerate() {
            v.iter().enumerate().for_each(|(s, v)| self.0[at + s * apart + i].store(v.to_bits(), Relaxed));
        }
    }
    /// What is at `at`, as many as `out` holds.
    pub(crate) fn get(&self, at: usize, out: &mut [f32]) {
        let n = out.len();
        out.iter_mut().zip(&self.0[at..][..n]).for_each(|(o, s)| *o = f32::from_bits(s.load(Relaxed)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool(n: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap()
    }

    #[test]
    fn every_part_goes_to_one_member() {
        for members in [1, 3, 4] {
            let shares = [0, 1, 7, 100, 3, 0, 64];
            let taken: Vec<Vec<AtomicUsize>> = shares.iter().map(|&n| (0..n).map(|_| AtomicUsize::new(0)).collect()).collect();
            let by = pool(members).install(|| {
                team(|m| {
                    let mut mine = 0;
                    for (s, &n) in shares.iter().enumerate() {
                        m.share(n, |p| {
                            taken[s][p].fetch_add(1, Relaxed);
                            mine += 1;
                        });
                    }
                    mine
                })
            });
            assert!(taken.iter().flatten().all(|n| n.load(Relaxed) == 1), "{members} members");
            assert_eq!((by.len(), by.iter().sum::<usize>()), (members, shares.iter().sum::<usize>()));
        }
    }

    #[test]
    fn each_row_is_of_one_member() {
        for (members, rows) in [(1, 3), (3, 8), (4, 2)] {
            let by = pool(members).install(|| team(|m| m.mine(rows).collect::<Vec<_>>()));
            // row s is of member s % members: who puts them together counts on it
            let want: Vec<Vec<usize>> = (0..members).map(|i| (0..rows).filter(|s| s % members == i).collect()).collect();
            assert_eq!(by, want);
        }
    }

    #[test]
    fn what_is_written_before_a_barrier_is_read_after_it() {
        let (members, n) = (4, 1000);
        let slots = Slots::new(members * n);
        pool(members).install(|| {
            team(|m| {
                let mut seen = vec![0.0; members * n];
                for round in 0..200 {
                    m.share(members, |p| slots.put(p * n, &vec![(round * members + p) as f32; n]));
                    slots.get(0, &mut seen);
                    assert!((0..members).all(|p| seen[p * n..][..n].iter().all(|&v| v == (round * members + p) as f32)));
                    // no one writes the next round before every member read this one
                    m.wait();
                }
            })
        });
    }

    #[test]
    fn a_member_that_fails_fails_the_team() {
        let failed = std::panic::catch_unwind(|| {
            pool(3).install(|| {
                let n = AtomicUsize::new(0);
                team(|m| {
                    if n.fetch_add(1, Relaxed) == 1 {
                        panic!("a member fails");
                    }
                    m.wait();
                })
            })
        });
        assert!(failed.is_err());
    }
}
