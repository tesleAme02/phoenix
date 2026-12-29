mod common;
use common::fixture;
use phoenix::draft::{Draft, Limits, WITH_DRAFTER, WITH_EXPERTS, draft};
use phoenix::model::{Model, Options};
use phoenix::sample::likeliest;

#[test]
fn nothing_after_a_short_match() {
    assert!(draft(&[], 9, WITH_EXPERTS).is_empty());
    assert!(draft(&[(1..12).collect::<Vec<_>>(), vec![99], (1..12).collect()].concat(), 9, WITH_EXPERTS).is_empty());
    assert!(draft(&(0..40).collect::<Vec<_>>(), 9, WITH_EXPERTS).is_empty());
}

#[test]
fn the_longer_the_match_the_more() {
    let guesses = |matched: u32| draft(&(0..60).chain([99]).chain(5..5 + matched).collect::<Vec<_>>(), 50, WITH_EXPERTS).to_vec();
    assert_eq!([12, 13, 18].map(guesses), [vec![17], vec![18, 19], (23..30).collect()]);
    let text: Vec<u32> = (0..60).chain([99]).chain(5..23).collect();
    assert_eq!(draft(&text, 3, WITH_EXPERTS), [23, 24, 25]);
    assert!(draft(&text, 0, WITH_EXPERTS).is_empty());
}

/// With a drafter that guesses the same, more is.
#[test]
fn with_a_drafter() {
    let guesses = |matched: u32, left: usize| {
        let text: Vec<u32> = (0..300).chain([999]).chain(5..5 + matched).collect();
        let got = draft(&text, left, WITH_DRAFTER);
        assert!(got.iter().copied().eq((5 + matched..).take(got.len())));
        got.len()
    };
    assert_eq!([15, 16, 17, 55, 56, 100].map(|matched| guesses(matched, 200)), [0, 15, 17, 93, 95, 95]);
    assert_eq!(guesses(100, 50), 50);
}

#[test]
fn the_longest_match_then_the_latest() {
    let part = |before: u32, after: u32| [before].into_iter().chain(1..18).chain([after]).chain(100..140);
    let end = || [60].into_iter().chain(1..18);
    let text: Vec<u32> = part(60, 70).chain(part(61, 71)).chain(end()).collect();
    assert_eq!(draft(&text, 1, WITH_EXPERTS), [70]);
    let text: Vec<u32> = part(61, 70).chain(part(62, 71)).chain(end()).collect();
    assert_eq!(draft(&text, 1, WITH_EXPERTS), [71]);
}

#[test]
fn a_long_repetition_is_quick() {
    let t = std::time::Instant::now();
    assert_eq!(draft(&vec![7; 200_000], 100, WITH_EXPERTS), [7; 31]);
    assert_eq!(draft(&vec![7; 200_000], 100, WITH_DRAFTER), [7; 95]);
    assert!(t.elapsed().as_secs() < 2);
}

/// What the model writes after `prompt`, and how many tokens each step computed.
fn write(m: &mut Model, prompt: &[u32], tokens: usize, guess: Option<Limits>) -> (Vec<u32>, Vec<usize>) {
    let mut scores = m.forward(prompt, 0, &mut || false).unwrap().unwrap();
    let (mut d, mut made, mut steps) = (Draft::new(prompt.to_vec()), Vec::new(), Vec::new());
    loop {
        let next = likeliest(m.scores(&mut scores, d.row()));
        made.push(next);
        if made.len() == tokens {
            let held = d.held();
            assert_eq!(held, [prompt, &made].concat()[..held.len()]);
            return (made, steps);
        }
        if d.push(next) {
            continue;
        }
        let (ids, pos) = d.step(guess.map_or(1, |_| tokens - made.len()), guess.unwrap_or(WITH_EXPERTS));
        assert_eq!(pos + 1, prompt.len() + made.len());
        scores = m.forward_each(&ids, pos, &mut || false).unwrap().unwrap();
        steps.push(ids.len());
        d.computed(ids);
    }
}

#[test]
fn guesses_do_not_change_the_text() {
    let (mut slow, mut fast, mut most) = (0, 0, 0);
    for (seed, chunk) in [(1, 1024), (2, 1024), (3, 4), (4, 1)] {
        let load = || Model::load(&fixture(), &Options { ram: 1 << 30, context: 600, chunk, threads: 4, readers: 4 }).unwrap();
        // a passage three times over: some guesses come right and some wrong
        let passage: Vec<u32> = (0..30).map(|i| (i * 37 + seed * 101) % 400).collect();
        let prompt = [&passage[..], &passage[3..], &passage[..20]].concat();
        let (want, n) = write(&mut load(), &prompt, 400, None);
        let (got, m) = write(&mut load(), &prompt, 400, Some(WITH_EXPERTS));
        assert_eq!(got, want);
        (slow, fast) = (slow + n.len(), fast + m.len());
        // so many at once that their scores are made in batches
        let (got, m) = write(&mut load(), &prompt, 400, Some(WITH_DRAFTER));
        assert_eq!(got, want);
        most = most.max(m.into_iter().max().unwrap());
    }
    assert!(slow == 4 * 399 && fast < slow / 2 && most > 48, "{fast} steps, {most} tokens at once");
}

#[test]
fn what_was_not_computed_is_not_held() {
    let prompt: Vec<u32> = (0..60).chain(5..23).collect();
    let mut d = Draft::new(prompt.clone());
    assert!(!d.push(23));
    let (ids, pos) = d.step(5, WITH_EXPERTS);
    assert_eq!((&ids[..], pos), (&[23, 24, 25, 26, 27][..], 78));
    d.computed(ids);
    // two guesses right and one wrong, and the step after it never ends
    assert!(d.push(24) && d.push(25) && !d.push(99));
    assert_eq!(d.step(9, WITH_EXPERTS), (vec![99], 81));
    assert_eq!(d.held(), [&prompt[..], &[23, 24, 25]].concat());
}
