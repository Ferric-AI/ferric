// Copyright 2022 The Ferric AI Project Developers
//! Runtime support for variables declared with a range type, `x : 0..n`.
use crate::distributions::Distribution;
use rand::Rng;

/// Returns `value`, or panics if it is not in `0..upper`.
#[doc(hidden)]
pub fn check_range(value: u64, upper: u64, variable: &str, range: &str) -> u64 {
    if value >= upper {
        out_of_range(value, upper, variable, range);
    }
    value
}

fn out_of_range(value: impl std::fmt::Display, upper: u64, variable: &str, range: &str) -> ! {
    panic!(
        "`{variable}` has the value {value}, which is outside its declared range `0..{range}` (0..{upper} here)"
    )
}

/// A distribution over whole numbers of any type, as a distribution over the
/// `u64` values in `0..upper`.
#[doc(hidden)]
pub struct InRange<D> {
    dist: D,
    upper: u64,
    variable: &'static str,
    range: &'static str,
}

impl<D> InRange<D> {
    pub fn new(dist: D, upper: u64, variable: &'static str, range: &'static str) -> InRange<D> {
        InRange {
            dist,
            upper,
            variable,
            range,
        }
    }
}

impl<R, D> Distribution<R> for InRange<D>
where
    R: Rng + ?Sized,
    D: Distribution<R>,
    D::Domain: Copy + std::fmt::Display + TryInto<u64> + TryFrom<u64>,
{
    type Domain = u64;

    fn sample(&self, rng: &mut R) -> u64 {
        let value = self.dist.sample(rng);
        match value.try_into() {
            Ok(value) => check_range(value, self.upper, self.variable, self.range),
            Err(_) => out_of_range(value, self.upper, self.variable, self.range),
        }
    }

    fn log_prob(&self, x: &u64) -> f64 {
        match D::Domain::try_from(*x) {
            Ok(value) if *x < self.upper => self.dist.log_prob(&value),
            _ => f64::NEG_INFINITY,
        }
    }

    fn is_discrete(&self) -> bool {
        self.dist.is_discrete()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributions::{Categorical, DiscreteUniform};
    use rand::rngs::ThreadRng;

    #[test]
    fn converts_any_integer_domain() {
        let mut rng = rand::thread_rng();
        let dist = InRange::new(Categorical::new(vec![0.0, 1.0]).unwrap(), 2, "x", "n");
        assert_eq!(Distribution::<ThreadRng>::sample(&dist, &mut rng), 1);
        assert_eq!(Distribution::<ThreadRng>::log_prob(&dist, &1), 0.0);
        assert!(Distribution::<ThreadRng>::is_discrete(&dist));

        let dist = InRange::new(DiscreteUniform::new(0, 9).unwrap(), 5, "x", "n");
        let log_prob = |x| Distribution::<ThreadRng>::log_prob(&dist, &x);
        assert!((log_prob(4) - 0.1f64.ln()).abs() < 1e-12);
        assert_eq!(log_prob(5), f64::NEG_INFINITY);
        assert_eq!(log_prob(u64::MAX), f64::NEG_INFINITY);
    }

    #[test]
    #[should_panic(expected = "`x` has the value 5, which is outside its declared range `0..n`")]
    fn sampling_past_the_range_panics() {
        let dist = InRange::new(DiscreteUniform::new(5, 5).unwrap(), 5, "x", "n");
        Distribution::<ThreadRng>::sample(&dist, &mut rand::thread_rng());
    }

    #[test]
    #[should_panic(expected = "`x` has the value -1, which is outside its declared range `0..n`")]
    fn sampling_a_negative_number_panics() {
        let dist = InRange::new(DiscreteUniform::new(-1, -1).unwrap(), 5, "x", "n");
        Distribution::<ThreadRng>::sample(&dist, &mut rand::thread_rng());
    }
}
