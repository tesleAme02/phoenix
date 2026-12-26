use phoenix::sample::{Sampler, Sampling, likeliest};

fn how(temperature: f32, top_p: f32) -> Sampling {
    Sampling { temperature, top_p, ..Default::default() }
}

#[test]
fn greedy_ignores_nan() {
    assert_eq!(likeliest(&[f32::NAN, 1.0, 3.0, f32::NAN, 3.0, 2.0]), 2);
    assert_eq!(Sampler::new(1).pick(&[f32::NAN, 1.0, 3.0], &how(0.0, 1.0)), 2);
    assert_eq!(Sampler::new(1).pick(&[f32::NAN; 3], &how(1.0, 0.5)), 0);
}

#[test]
fn greedy_takes_the_first_of_the_highest() {
    let inf = f32::INFINITY;
    for (x, want) in [
        (vec![], 0),
        (vec![f32::NAN; 4], 0),
        (vec![f32::NAN, -inf, -inf], 1),
        (vec![-inf, f32::NAN, -inf], 0),
        (vec![-0.0, 0.0, -1.0], 0),
        (vec![1.0, 2.0, inf, 2.0, inf], 2),
        (vec![2.0, f32::NAN, 2.0, 1.5], 0),
    ] {
        assert_eq!(likeliest(&x), want, "{x:?}");
    }
    // a vocabulary's worth, with not-a-numbers about: as one comparison after another finds it
    let mut x: Vec<f32> = (0..262_144u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 8) as f32 / 1e5).collect();
    for i in (0..x.len()).step_by(997) {
        x[i] = f32::NAN;
    }
    let mut best = 0;
    for (i, v) in x.iter().enumerate() {
        if *v > x[best] || x[best].is_nan() && !v.is_nan() {
            best = i;
        }
    }
    assert_eq!(likeliest(&x), best as u32);
}

#[test]
fn top_p_keeps_the_crossing_token() {
    // 0.5, 0.3, 0.2: 0.6 needs the first two, and no more
    let x = [0.2f32.ln(), 0.5f32.ln(), 0.3f32.ln()];
    let mut s = Sampler::new(7);
    let mut seen = [0; 3];
    for _ in 0..10_000 {
        seen[s.pick(&x, &how(1.0, 0.6)) as usize] += 1;
    }
    assert_eq!(seen[0], 0);
    let share = seen[1] as f64 / 1e4;
    assert!((share - 0.625).abs() < 0.02, "{share}");
}

#[test]
fn whole_vocabulary_by_probability() {
    // more tokens than the first sorted part holds, in both ways
    let x: Vec<f32> = (0..1000).map(|i| if i < 500 { 0.0 } else { 3f32.ln() }).collect();
    for top_p in [1.0, 0.999] {
        let mut s = Sampler::new(3);
        let high = (0..20_000).filter(|_| s.pick(&x, &how(1.0, top_p)) >= 500).count() as f64 / 2e4;
        assert!((high - 0.75).abs() < 0.02, "{top_p}: {high}");
    }
}

#[test]
fn low_temperature_sharpens() {
    let mut s = Sampler::new(5);
    assert!((0..1000).all(|_| s.pick(&[1.0, 2.0, 1.5], &how(0.01, 0.95)) == 1));
}

#[test]
fn only_the_likeliest_few() {
    // 0.5, 0.3, 0.2
    let x = [0.2f32.ln(), 0.5f32.ln(), 0.3f32.ln()];
    let seen = |how: Sampling| {
        let mut s = Sampler::new(11);
        let mut seen = [0; 3];
        (0..5000).for_each(|_| seen[s.pick(&x, &how) as usize] += 1);
        seen.map(|n| n > 0)
    };
    let any = how(1.0, 1.0);
    assert_eq!(seen(any), [true; 3]);
    assert_eq!(seen(Sampling { top_k: 2, ..any }), [false, true, true]);
    assert_eq!(seen(Sampling { top_k: 1, ..any }), [false, true, false]);
    assert_eq!(seen(Sampling { top_k: 9, ..any }), [true; 3]);
    // at least so likely beside the likeliest: 0.2 is 0.4 of 0.5, and 0.3 is 0.6
    assert_eq!(seen(Sampling { min_p: 0.5, ..any }), [false, true, true]);
    assert_eq!(seen(Sampling { min_p: 1.0, ..any }), [false, true, false]);
    // whichever leaves fewer
    assert_eq!(seen(Sampling { min_p: 0.5, top_k: 1, ..any }), [false, true, false]);
    assert_eq!(seen(Sampling { min_p: 0.1, top_p: 0.6, ..any }), [false, true, true]);
}

/// A whole vocabulary, as Gemma's, with what a guide forbids and not-a-numbers about: the picks are
/// those of going through every token in order of its probability.
#[test]
fn a_large_vocabulary_as_one_token_after_another() {
    let mut random = 9u64;
    let mut uniform = || {
        random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (random >> 40) as f32 / (1 << 24) as f32
    };
    // most of them far from the likeliest, and fewer the nearer
    let mut x: Vec<f32> = (0..262_144).map(|_| 25.0 * uniform().powi(8) - 5.0).collect();
    for i in (0..x.len()).step_by(997) {
        x[i] = if i % 2 == 0 { f32::NAN } else { f32::NEG_INFINITY };
    }
    for (temperature, top_p, top_k, min_p) in [
        (1.0, 0.95, 64, 0.0),
        (1.0, 0.95, 0, 0.0),
        (0.7, 0.8, 0, 0.0),
        (2.0, 0.999, 0, 0.0),
        (1.0, 1.0, 20, 0.0),
        (1.5, 1.0, 0, 0.05),
        (1.0, 1.0, 0, 0.0),
    ] {
        let s = Sampling { temperature, top_p, top_k, min_p, ..Default::default() };
        let top = x.iter().copied().fold(f32::MIN, f32::max) as f64;
        let p = |x: f32| if x.is_nan() { 0.0 } else { ((x as f64 - top) / temperature as f64).exp() };
        let mut all: Vec<(f64, usize)> = x.iter().enumerate().map(|(i, &x)| (p(x), i)).collect();
        let mut kept: f64 = all.iter().map(|a| a.0).sum();
        if (top_p, top_k, min_p) != (1.0, 0, 0.0) {
            let cut = top_p as f64 * kept;
            all.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            kept = 0.0;
            let mut n = 0;
            while kept < cut && (top_k == 0 || n < top_k) && all[n].0 >= min_p as f64 {
                kept += all[n].0;
                n += 1;
            }
            all.truncate(n);
        }
        for seed in 0..100u64 {
            // the sampler's own numbers: SplitMix64
            let z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let z = (z ^ z >> 30).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let z = (z ^ z >> 27).wrapping_mul(0x94D0_49BB_1331_11EB);
            let r = ((z ^ z >> 31) >> 11) as f64 / (1u64 << 53) as f64 * kept;
            let mut sum = 0.0;
            let want = all.iter().find(|a| {
                sum += a.0;
                sum > r
            });
            assert_eq!(Sampler::new(seed).pick(&x, &s), want.unwrap().1 as u32, "{s:?}, seed {seed}");
        }
    }
}
