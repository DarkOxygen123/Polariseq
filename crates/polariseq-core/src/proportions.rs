//! Comparing cell-type proportions between conditions, with samples as
//! replicates.
//!
//! The steps are propeller's (Phipson, Sim, Porrello, Hewitt, Powell and
//! Oshlack 2022):
//!
//! 1. count the cells of each type in each sample,
//! 2. transform the sample's proportions (logit, or arcsine square root),
//! 3. a linear model for each cell type, on the design of
//!    [`crate::design`],
//! 4. empirical Bayes moderation of the variances (Smyth 2004),
//! 5. Benjamini-Hochberg adjusted p-values over the cell types.
//!
//! The moderation is the ordinary one, without a trend and without robust
//! weighting. Each condition is tested against the reference, where propeller
//! tests more than two groups together (ANOVA). The linear model, the
//! moderation and the moderated t are those of [`crate::pseudobulk`].
//!
//! Proportions sum to one, so a type that expands lowers the shares of the
//! others, whether or not their numbers change.

use crate::design::{check_conditions, design, Covariate, FitError, RANK};
use crate::pseudobulk::{linear_fit, moderate, test_coefficient};

/// How a proportion is transformed before the linear model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Transform {
    /// `ln(p/(1 − p))`, with 0.5 added to every count first.
    Logit,
    /// `asin(sqrt(p))`.
    Asin,
}

/// One condition's comparison with the reference, cell type by cell type.
#[derive(Debug, Clone, Default)]
pub struct ProportionComparison {
    /// The condition compared with the reference.
    pub condition: u32,
    /// Mean proportion over the reference's samples.
    pub mean_reference: Vec<f64>,
    /// Mean proportion over the condition's samples.
    pub mean_condition: Vec<f64>,
    /// The design's coefficient, on the transformed scale.
    pub coefficient: Vec<f64>,
    /// Moderated t.
    pub t: Vec<f64>,
    /// Two-sided p-value.
    pub p_value: Vec<f64>,
    /// Benjamini-Hochberg adjusted p-value, over the cell types.
    pub adj_p_value: Vec<f64>,
}

/// The test of every cell type's proportion.
#[derive(Debug, Clone, Default)]
pub struct ProportionFit {
    /// One comparison per condition other than the reference present.
    pub comparisons: Vec<ProportionComparison>,
    /// Whether the design blocked on the replicate.
    pub paired: bool,
    /// Residual degrees of freedom of the linear model.
    pub df_residual: f64,
    /// The prior's degrees of freedom.
    pub df_prior: f64,
    /// Covariates (indices) in the design.
    pub covariates_used: Vec<usize>,
    /// Covariates (indices) left out because they add nothing to the design.
    pub covariates_left_out: Vec<usize>,
}

/// The transformed proportions, samples × types, from the counts.
fn transformed(counts: &[f64], k: usize, transform: Transform) -> Vec<f64> {
    counts
        .chunks_exact(k)
        .flat_map(|row| {
            let added = match transform {
                Transform::Logit => 0.5,
                Transform::Asin => 0.0,
            };
            let total: f64 = row.iter().map(|c| c + added).sum();
            row.iter().map(move |c| {
                let p = (c + added) / total;
                match transform {
                    Transform::Logit => (p / (1.0 - p)).ln(),
                    Transform::Asin => p.sqrt().asin(),
                }
            })
        })
        .collect()
}

/// Test the proportions of `k` cell types in `n` samples between conditions.
/// `counts` is samples × types (row-major) cell counts, each sample with at
/// least one cell; `condition[s]` and `replicate[s]` are each sample's codes
/// and `covariates` their values per sample.
///
/// # Errors
/// Returns why a fit is impossible: fewer than two cell types, fewer than two
/// samples of the reference or of a condition, no residual degrees of freedom,
/// or a condition confounded with the rest of the design.
///
/// # Panics
/// Panics if `counts` is not `n × k` or the other inputs do not have `n`
/// samples.
#[allow(clippy::too_many_arguments)] // the samples' description and options
pub fn compare_proportions(
    counts: &[f64],
    n: usize,
    k: usize,
    condition: &[u32],
    reference: u32,
    replicate: &[u32],
    covariates: &[Covariate],
    transform: Transform,
) -> Result<ProportionFit, FitError> {
    assert_eq!(counts.len(), n * k, "samples × types");
    assert_eq!(condition.len(), n, "one condition per sample");
    if k < 2 {
        return Err(FitError::Unfit("at least two cell types are needed".into()));
    }
    check_conditions(condition, reference)?;
    if condition
        .iter()
        .any(|&c| condition.iter().filter(|&&x| x == c).count() < 2)
    {
        return Err(FitError::Unfit(
            "at least two samples are needed in the reference and in each condition".into(),
        ));
    }
    let design = design(condition, reference, replicate, covariates)?;
    let values = transformed(counts, k, transform);
    let fit =
        linear_fit(&design.columns, &values, k).ok_or_else(|| FitError::Unfit(RANK.into()))?;
    let moderation = moderate(&fit, None);

    let share: Vec<f64> = counts
        .chunks_exact(k)
        .flat_map(|row| {
            let total: f64 = row.iter().sum();
            row.iter().map(move |c| c / total)
        })
        .collect();
    let mean_share = |code: u32| -> Vec<f64> {
        let rows: Vec<usize> = (0..n).filter(|&i| condition[i] == code).collect();
        (0..k)
            .map(|j| rows.iter().map(|&i| share[i * k + j]).sum::<f64>() / rows.len() as f64)
            .collect()
    };
    let comparisons = design
        .conditions
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let test = test_coefficient(&fit, &moderation, design.first_condition + i);
            ProportionComparison {
                condition: c,
                mean_reference: mean_share(reference),
                mean_condition: mean_share(c),
                coefficient: test.coefficient,
                t: test.t,
                p_value: test.p_value,
                adj_p_value: test.adj_p_value,
            }
        })
        .collect();
    Ok(ProportionFit {
        comparisons,
        paired: design.paired,
        df_residual: fit.df,
        df_prior: moderation.df_prior,
        covariates_used: design.used,
        covariates_left_out: design.left_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms() {
        let logit = transformed(&[0.0, 9.0], 2, Transform::Logit);
        // (0 + 0.5) / 10 and (9 + 0.5) / 10.
        assert!((logit[0] - (0.05f64 / 0.95).ln()).abs() < 1e-15);
        assert!((logit[0] + logit[1]).abs() < 1e-14);
        let asin = transformed(&[1.0, 3.0], 2, Transform::Asin);
        assert!((asin[0] - std::f64::consts::FRAC_PI_6).abs() < 1e-15);
        assert!((asin[1] - std::f64::consts::FRAC_PI_3).abs() < 1e-15);
    }

    #[test]
    fn two_types_mirror_each_other_and_are_not_moderated() {
        let counts = [
            30.0, 70.0, 42.0, 58.0, 35.0, 65.0, 61.0, 39.0, 55.0, 45.0, 70.0, 30.0,
        ];
        let fit = compare_proportions(
            &counts,
            6,
            2,
            &[0, 0, 0, 1, 1, 1],
            0,
            &[0, 1, 2, 3, 4, 5],
            &[],
            Transform::Logit,
        )
        .unwrap();
        assert_eq!(fit.df_prior, 0.0);
        assert_eq!(fit.df_residual, 4.0);
        let c = &fit.comparisons[0];
        assert!((c.t[0] + c.t[1]).abs() < 1e-12 && c.t[0] > 0.0);
        assert!((c.mean_reference[0] - (0.30 + 0.42 + 0.35) / 3.0).abs() < 1e-15);
    }

    #[test]
    fn refuses_one_type_or_one_sample() {
        let why = |counts: &[f64], k: usize, condition: &[u32]| {
            let n = condition.len();
            let replicate: Vec<u32> = (0..n as u32).collect();
            compare_proportions(counts, n, k, condition, 0, &replicate, &[], Transform::Asin)
                .unwrap_err()
                .explain(&[], "donor", &[])
        };
        assert!(why(&[5.0, 6.0, 7.0, 8.0], 1, &[0, 0, 1, 1]).contains("two cell types"));
        assert!(why(&[5.0, 6.0, 7.0, 8.0, 9.0, 1.0], 2, &[0, 0, 1]).contains("two samples"));
    }
}
