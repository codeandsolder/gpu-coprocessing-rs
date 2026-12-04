//! Measured service-time model. No device or codec constants are inferred.
use crate::{Error, Result};
use std::time::{Duration, Instant};

/// One measured upper geometry and its estimated wall-clock service time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    /// Number of independent frames in the measured batch.
    pub frames: usize,
    /// Maximum frame length in the measured batch.
    pub frame_bytes: usize,
    /// Service estimate, excluding queue dwell.
    pub service: Duration,
}

/// Device/codec-specific measurements. Geometry outside the calibrated
/// envelope is not eligible for GPU admission.
#[derive(Clone, Debug)]
pub struct Profile(Vec<Sample>);

impl Profile {
    /// Construct a nonempty profile with distinct, nonzero geometries.
    /// # Errors
    /// Returns Range for duplicate/invalid samples.
    pub fn new(mut samples: Vec<Sample>) -> Result<Self> {
        samples.sort_unstable_by_key(|s| (s.frames, s.frame_bytes));
        if samples.is_empty()
            || samples
                .iter()
                .any(|s| s.frames == 0 || s.frame_bytes == 0 || s.service.is_zero())
            || samples
                .windows(2)
                .any(|p| p[0].frames == p[1].frames && p[0].frame_bytes == p[1].frame_bytes)
        {
            return Err(Error::Range);
        }
        Ok(Self(samples))
    }

    fn covering(&self, frames: usize, frame_bytes: usize) -> Option<&Sample> {
        self.0
            .iter()
            .filter(|s| s.frames >= frames && s.frame_bytes >= frame_bytes)
            .min_by_key(|s| {
                (
                    s.frames.saturating_mul(s.frame_bytes),
                    s.frames,
                    s.frame_bytes,
                )
            })
    }

    /// Estimate service from the smallest calibrated covering geometry.
    /// Estimates are scheduling hints, not deadline guarantees.
    #[must_use = "Use the measured service estimate"]
    pub fn estimate(&self, frames: usize, frame_bytes: usize) -> Option<Duration> {
        self.covering(frames, frame_bytes).map(|s| s.service)
    }

    pub(super) fn samples(&self) -> &[Sample] {
        &self.0
    }

    pub(super) fn raise(
        &mut self,
        frames: usize,
        frame_bytes: usize,
        elapsed: Duration,
        weight: u32,
    ) -> bool {
        if self
            .estimate(frames, frame_bytes)
            .is_some_and(|service| elapsed > service)
        {
            self.observe(frames, frame_bytes, elapsed, weight)
        } else {
            false
        }
    }

    pub(super) fn observe(
        &mut self,
        frames: usize,
        frame_bytes: usize,
        elapsed: Duration,
        weight: u32,
    ) -> bool {
        // A smaller observation may raise a covering estimate when the
        // device slows down, but cannot lower a larger geometry estimate.
        let Some(covering) = self.covering(frames, frame_bytes).copied() else {
            return false;
        };
        let exact = covering.frames == frames && covering.frame_bytes == frame_bytes;
        if !exact && elapsed <= covering.service {
            return false;
        }
        if let Some(s) = self
            .0
            .iter_mut()
            .find(|s| s.frames == covering.frames && s.frame_bytes == covering.frame_bytes)
        {
            s.service = s
                .service
                .saturating_sub(s.service / weight)
                .saturating_add(elapsed / weight)
                .max(Duration::from_nanos(1));
            return s.service > covering.service;
        }
        false
    }
}

pub(super) fn add(at: Instant, time: Duration) -> Option<Instant> {
    at.checked_add(time)
}

/// Simulate the CPU-only finishing time of a prefix on independent workers.
/// Each worker owns a measured CPU profile and its predicted availability.
pub(super) fn cpu_finish(
    lanes: &mut [(Instant, &Profile)],
    sizes: impl Iterator<Item = usize>,
) -> Option<Instant> {
    let mut finish = None;
    for size in sizes {
        let (index, ready) = lanes
            .iter()
            .enumerate()
            .filter_map(|(i, (at, profile))| Some((i, add(*at, profile.estimate(1, size)?)?)))
            .min_by_key(|(_, end)| *end)?;
        lanes[index].0 = ready;
        finish = Some(finish.map_or(ready, |old: Instant| old.max(ready)));
    }
    finish
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(frames: usize, frame_bytes: usize, millis: u64) -> Sample {
        Sample {
            frames,
            frame_bytes,
            service: Duration::from_millis(millis),
        }
    }

    #[test]
    fn geometry_is_bounded_and_learning_is_exact() -> Result<()> {
        let mut p = Profile::new(vec![
            sample(1, 16, 1),
            sample(4, 16, 3),
            sample(1, 64, 4),
            sample(4, 64, 10),
        ])?;
        assert_eq!(p.estimate(2, 15), Some(Duration::from_millis(3)));
        assert_eq!(p.estimate(5, 16), None);
        assert_eq!(p.estimate(1, 65), None);
        p.observe(2, 15, Duration::from_millis(1), 2);
        assert_eq!(p.estimate(4, 16), Some(Duration::from_millis(3)));
        p.observe(4, 16, Duration::from_millis(5), 2);
        assert_eq!(p.estimate(4, 16), Some(Duration::from_millis(4)));
        assert!(Profile::new(vec![sample(1, 16, 1), sample(1, 16, 2)]).is_err());
        Ok(())
    }

    #[test]
    fn projected_cpu_completion_accounts_for_parallel_workers() -> Result<()> {
        let p = Profile::new(vec![sample(1, 64, 1)])?;
        let now = Instant::now();
        let mut lanes = [(now, &p), (now + Duration::from_millis(1), &p)];
        assert_eq!(
            cpu_finish(&mut lanes, [64, 64, 64, 64].into_iter()),
            Some(now + Duration::from_millis(3))
        );
        Ok(())
    }
}
