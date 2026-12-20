use colibri_rs::sample::{Sampler, likeliest};

#[test]
fn greedy_ignores_nan() {
    assert_eq!(likeliest(&[f32::NAN, 1.0, 3.0, f32::NAN, 3.0, 2.0]), 2);
    assert_eq!(Sampler::new(1).pick(&[f32::NAN, 1.0, 3.0], 0.0, 1.0), 2);
    assert_eq!(Sampler::new(1).pick(&[f32::NAN; 3], 1.0, 0.5), 0);
}

#[test]
fn top_p_keeps_the_crossing_token() {
    // 0.5, 0.3, 0.2: 0.6 needs the first two, and no more
    let x = [0.2f32.ln(), 0.5f32.ln(), 0.3f32.ln()];
    let mut s = Sampler::new(7);
    let mut seen = [0; 3];
    for _ in 0..10_000 {
        seen[s.pick(&x, 1.0, 0.6) as usize] += 1;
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
        let high = (0..20_000).filter(|_| s.pick(&x, 1.0, top_p) >= 500).count() as f64 / 2e4;
        assert!((high - 0.75).abs() < 0.02, "{top_p}: {high}");
    }
}

#[test]
fn low_temperature_sharpens() {
    let mut s = Sampler::new(5);
    assert!((0..1000).all(|_| s.pick(&[1.0, 2.0, 1.5], 0.01, 0.95) == 1));
}
