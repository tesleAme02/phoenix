//! The attention of a few rows, as in writing and guessing, by a team of the pool's threads. Rows and
//! heads give the members parts of different sizes, and often fewer than there are members; the
//! positions, and the columns of what they give, are as many as one wants.

use crate::kernels::Store;
use crate::team::{Member, Slots};
use std::ops::Range;
use std::sync::RwLock;

/// Numbers that a member writes and, after a barrier, any of them reads.
type Buffers<T> = Vec<RwLock<Vec<T>>>;

/// What the members of a team give one another, kept from a layer to the next: made and dropped with
/// each, it left the allocator holding 100 MB more.
pub(super) struct Attention<T: Store> {
    /// The queries of each row for a head of keys, as `T::sums` takes them.
    asked: Buffers<T::Asked>,
    /// What each query's products are to be multiplied by, and then the sums by its weights.
    by: Slots,
    /// The products of all the rows' queries for a head of keys at some positions, and those positions' scales.
    sums: Buffers<f32>,
    scales: Buffers<[f32; 2]>,
    /// Each query's weights for the positions that any row sees.
    weights: Buffers<f32>,
}

impl<T: Store> Attention<T> {
    /// For up to `rows` rows of `heads` queries, over up to `positions` positions.
    pub(super) fn new(rows: usize, heads: usize, positions: usize) -> Attention<T> {
        fn buffers<T>(n: usize) -> Buffers<T> {
            (0..n).map(|_| RwLock::default()).collect()
        }
        let (queries, parts) = (rows * heads, heads * positions.div_ceil(32));
        Attention {
            asked: buffers(queries),
            by: Slots::new(queries),
            sums: buffers(parts),
            scales: buffers(parts),
            weights: buffers(queries),
        }
    }

    /// What `k::attend` gives each row, to the bit: row s's queries are `per` of `d` values for each of
    /// `kv_heads` heads of keys, and see the positions `sees[s]`, that start and end no later than the
    /// next row's. `ask(s * kv_heads + h, q)` writes those for head h in `q`; `view` is a part of the
    /// keys, or else of the values, at some positions; and `give` takes values of what the rows are
    /// given and where they go in it: whole 32s, if the queries that share keys have them. `room` is
    /// the member's own, to use again.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run<'a>(
        &self,
        m: &Member,
        [kv_heads, per, d]: [usize; 3],
        sees: &[Range<usize>],
        room: &mut Vec<f32>,
        ask: impl Fn(usize, &mut [f32]),
        view: impl Fn(bool, Range<usize>, Range<usize>) -> Vec<&'a [T]>,
        give: impl Fn(usize, &[f32]),
    ) where
        T: 'a,
    {
        let (rows, fours, key) = (sees.len(), per.next_multiple_of(4), T::key(d));
        let seen = sees[0].start..sees[rows - 1].end;
        m.share(rows * kv_heads, |i| {
            room.resize(per * d, 0.0);
            ask(i, room);
            room.chunks_exact_mut(d).enumerate().for_each(|(q, x)| self.by.put(i * per + q, &[T::round(x)]));
            let mut asked = self.asked[i].write().unwrap();
            asked.resize(fours * d, T::Asked::default());
            asked.chunks_exact_mut(4 * d).zip(room.chunks(4 * d)).for_each(|(t, q)| T::turn(t, q, d));
        });

        // some positions for all the rows at once, so that their keys come from memory once
        let blocks = in_parts(seen.len(), (seen.len() / 8).clamp(32, 128));
        m.share(blocks.len() * kv_heads, |i| {
            let (t, h) = (&blocks[i / kv_heads], i % kv_heads);
            let asked: Vec<_> = (0..rows).map(|s| self.asked[s * kv_heads + h].read().unwrap()).collect();
            let asked: Vec<_> = asked.iter().flat_map(|q| q.chunks_exact(4 * d)).collect();
            let (mut sums, mut scales) = (self.sums[i].write().unwrap(), self.scales[i].write().unwrap());
            sums.resize(rows * fours * t.len(), 0.0);
            scales.clear();
            let keys = view(true, h * key..(h + 1) * key, seen.start + t.start..seen.start + t.end);
            T::sums(&mut sums, &asked, &keys, d);
            T::scales(&keys, d, &mut scales);
        });

        m.share(rows * kv_heads * per, |i| {
            let (s, h, one) = (i / per / kv_heads, i / per % kv_heads, i % per);
            let (mut weights, mut scales) = (self.weights[i].write().unwrap(), Vec::new());
            weights.clear();
            for (b, t) in blocks.iter().enumerate() {
                let sums = self.sums[b * kv_heads + h].read().unwrap();
                weights.extend_from_slice(&sums[(s * fours + one) * t.len()..][..t.len()]);
                scales.extend_from_slice(&self.scales[b * kv_heads + h].read().unwrap());
            }
            // a position that the row does not see adds nothing
            let see = sees[s].start - seen.start..sees[s].end - seen.start;
            weights[..see.start].fill(0.0);
            weights[see.end..].fill(0.0);
            let mut by = [0.0];
            self.by.get(i, &mut by);
            self.by.put(i, &[T::weigh(&mut weights[see.clone()], by[0], scales.get(see).unwrap_or_default())]);
        });

        let columns = columns(d, kv_heads, m.members());
        m.share(kv_heads * columns.len(), |i| {
            let (h, r) = (i / columns.len(), &columns[i % columns.len()]);
            let at = |q: usize| (q / per * kv_heads + h) * per + q % per;
            let weights: Vec<_> = (0..rows * per).map(|q| self.weights[at(q)].read().unwrap()).collect();
            let weights: Vec<_> = weights.iter().map(|w| &w[..]).collect();
            let mut by = vec![0.0; rows * per];
            by.iter_mut().enumerate().for_each(|(q, by)| self.by.get(at(q), std::slice::from_mut(by)));
            room.resize(rows * per * r.len(), 0.0);
            T::mix(room, &weights, &by, &view(false, h * d + r.start..h * d + r.end, seen.clone()), r.len());
            // a whole head may have no whole 32s: a row's that share keys go together
            let some = if r.len() == d { per } else { 1 };
            room.chunks_exact(some * r.len()).enumerate().for_each(|(i, y)| give(at(i * some) * d + r.start, y));
        });
    }
}

/// `0..n` in parts of about `some`, and of whole 32s but for the last.
fn in_parts(n: usize, some: usize) -> Vec<Range<usize>> {
    let part = n.div_ceil(((n + some / 2) / some).max(1)).next_multiple_of(32);
    (0..n).step_by(part).map(|t| t..n.min(t + part)).collect()
}

/// The columns of a head's values, in the fewest parts that give every member as many.
fn columns(d: usize, kv_heads: usize, members: usize) -> Vec<Range<usize>> {
    let parts = (1..=members).find(|p| p * kv_heads % members == 0).unwrap_or(1);
    in_parts(d, d.div_ceil(parts))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels as k;
    use crate::team::team;
    use half::f16;

    /// Whatever the rows, the threads and the positions that each row sees, and so however the parts fall, each
    /// query takes what `attend` gives it by itself.
    #[test]
    fn attention_in_parts_is_that_of_each_query() {
        in_parts_as_whole::<f16>();
        in_parts_as_whole::<i8>();
    }

    fn in_parts_as_whole<T: Store>() {
        let noise = |n: usize, by: usize| (0..n).map(|i| ((i * by + by) * 7919 % 4001) as f32 * 5e-4 - 1.0).collect::<Vec<f32>>();
        // heads of keys, the queries for each, and their values
        for [kv_heads, per, hd] in [[2, 4, 64], [1, 2, 32], [3, 5, 96], [2, 2, 20]] {
            let (kv, key) = (kv_heads * hd, T::key(hd));
            let (mut keys, mut values) = (vec![T::default(); 700 * kv_heads * key], vec![T::default(); 700 * kv]);
            let rows = keys.chunks_exact_mut(key).zip(values.chunks_exact_mut(hd));
            let floats = (noise(700 * kv, 3), noise(700 * kv, 11));
            floats.0.chunks_exact(hd).zip(floats.1.chunks_exact(hd)).zip(rows).for_each(|((key, value), (k, v))| T::keep(key, value, k, v));
            let view = |of_keys: bool, part: Range<usize>, t: Range<usize>| -> Vec<&[T]> {
                let (all, kv) = if of_keys { (&keys, kv_heads * key) } else { (&values, kv) };
                all.chunks_exact(kv).skip(t.start).take(t.len()).map(|x| &x[part.clone()]).collect()
            };
            for (threads, len, rows, window) in
                [(1, 700, 3, 700), (3, 1, 1, 9), (4, 33, 4, 9), (4, 300, 2, 700), (3, 700, 1, 700), (4, 700, 4, 512), (2, 131, 8, 1)]
            {
                let sees: Vec<_> = (len + 1 - rows..=len).map(|end: usize| end.saturating_sub(window)..end).collect();
                let q = noise(rows * kv * per, 5);
                let mut want = vec![0.0; q.len()];
                for (i, (y, q)) in want.chunks_exact_mut(per * hd).zip(q.chunks_exact(per * hd)).enumerate() {
                    let (see, h) = (&sees[i / kv_heads], i % kv_heads);
                    let (keys, values) = (view(true, h * key..(h + 1) * key, see.clone()), view(false, h * hd..(h + 1) * hd, see.clone()));
                    k::attend(y, q, &keys, &values, hd, 1.0);
                }
                let (attention, into) = (Attention::<T>::new(rows, kv_heads * per, 700), Slots::new(q.len()));
                rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap().install(|| {
                    team(|m| {
                        let ask = |i: usize, to: &mut [f32]| to.copy_from_slice(&q[i * per * hd..][..per * hd]);
                        // again in the room of a longer conversation, as from a layer to the next
                        for sees in [&sees, &vec![0..700; rows], &sees] {
                            attention.run(m, [kv_heads, per, hd], sees, &mut Vec::new(), ask, view, |at, y| into.put(at, y));
                        }
                    })
                });
                let mut got = vec![9.0; q.len()];
                into.get(0, &mut got);
                let bits = |y: Vec<f32>| y.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                assert_eq!(bits(got), bits(want), "{rows} rows after {len}, {window} seen, {threads} threads, {kv_heads} x {per} x {hd}");
            }
        }
    }

    /// Every member gets as much of the values, whatever the threads.
    #[test]
    fn no_member_waits_for_columns() {
        for (hd, kv_heads, members, parts) in
            [(512, 2, 4, 2), (256, 2, 4, 2), (256, 2, 3, 3), (512, 2, 1, 1), (512, 1, 4, 4), (512, 8, 4, 1)]
        {
            let all = columns(hd, kv_heads, members);
            assert_eq!((all.len(), all[0].start, all[parts - 1].end), (parts, 0, hd), "{hd} of {kv_heads} by {members}");
        }
    }
}
