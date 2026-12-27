mod common;
use common::fixture;
use phoenix::draft::{Draft, draft};
use phoenix::model::{Model, Options};
use phoenix::sample::likeliest;

#[test]
fn nothing_after_a_short_match() {
    assert!(draft(&[], 9).is_empty());
    assert!(draft(&[(1..16).collect::<Vec<_>>(), vec![99], (1..16).collect()].concat(), 9).is_empty());
    assert!(draft(&(0..40).collect::<Vec<_>>(), 9).is_empty());
}

#[test]
fn the_longer_the_match_the_more() {
    let text: Vec<u32> = (0..60).chain([99]).chain(5..23).collect();
    assert_eq!(draft(&text, 50), (23..29).collect::<Vec<_>>());
    assert_eq!(draft(&text, 3), [23, 24, 25]);
    assert!(draft(&text, 0).is_empty());
}

#[test]
fn the_longest_match_then_the_latest() {
    let part = |before: u32, after: u32| [before].into_iter().chain(1..18).chain([after]).chain(100..140);
    let end = || [60].into_iter().chain(1..18);
    let text: Vec<u32> = part(60, 70).chain(part(61, 71)).chain(end()).collect();
    assert_eq!(draft(&text, 1), [70]);
    let text: Vec<u32> = part(61, 70).chain(part(62, 71)).chain(end()).collect();
    assert_eq!(draft(&text, 1), [71]);
}

#[test]
fn a_long_repetition_is_quick() {
    let t = std::time::Instant::now();
    assert_eq!(draft(&vec![7; 200_000], 100), [7; 31]);
    assert!(t.elapsed().as_secs() < 2);
}

/// What the model writes after `prompt`, and in how many steps.
fn write(m: &mut Model, prompt: &[u32], tokens: usize, guess: bool) -> (Vec<u32>, usize) {
    let vocab = m.config().vocab;
    let mut scores = m.forward(prompt, 0, &mut || false).unwrap().unwrap();
    let (mut d, mut made, mut steps) = (Draft::new(prompt.to_vec()), Vec::new(), 0);
    loop {
        let next = likeliest(&scores[d.row() * vocab..][..vocab]);
        made.push(next);
        if made.len() == tokens {
            let held = d.held();
            assert_eq!(held, [prompt, &made].concat()[..held.len()]);
            return (made, steps);
        }
        if d.push(next) {
            continue;
        }
        let (ids, pos) = d.step(if guess { tokens - made.len() } else { 1 });
        assert_eq!(pos + 1, prompt.len() + made.len());
        scores = m.forward_each(&ids, pos, &mut || false).unwrap().unwrap();
        d.computed(ids);
        steps += 1;
    }
}

#[test]
fn guesses_do_not_change_the_text() {
    let (mut slow, mut fast) = (0, 0);
    for (seed, chunk) in [(1, 1024), (2, 1024), (3, 4), (4, 1)] {
        let load = || Model::load(&fixture(), &Options { ram: 1 << 30, context: 600, chunk, threads: 4, readers: 4 }).unwrap();
        // a passage three times over: some guesses come right and some wrong
        let passage: Vec<u32> = (0..30).map(|i| (i * 37 + seed * 101) % 400).collect();
        let prompt = [&passage[..], &passage[3..], &passage[..20]].concat();
        let (want, n) = write(&mut load(), &prompt, 200, false);
        let (got, m) = write(&mut load(), &prompt, 200, true);
        assert_eq!(got, want);
        (slow, fast) = (slow + n, fast + m);
    }
    assert!(slow == 4 * 199 && fast < slow / 2, "{fast} steps");
}

#[test]
fn what_was_not_computed_is_not_held() {
    let prompt: Vec<u32> = (0..60).chain(5..23).collect();
    let mut d = Draft::new(prompt.clone());
    assert!(!d.push(23));
    let (ids, pos) = d.step(5);
    assert_eq!((&ids[..], pos), (&[23, 24, 25, 26, 27][..], 78));
    d.computed(ids);
    // two guesses right and one wrong, and the step after it never ends
    assert!(d.push(24) && d.push(25) && !d.push(99));
    assert_eq!(d.step(9), (vec![99], 81));
    assert_eq!(d.held(), [&prompt[..], &[23, 24, 25]].concat());
}
