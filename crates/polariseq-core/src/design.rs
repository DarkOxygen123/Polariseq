//! The design matrix of a comparison of conditions, shared by the expression
//! test ([`crate::pseudobulk`]) and the cell-type proportion test
//! ([`crate::proportions`]).
//!
//! The columns are, in this order: the intercept, the replicate blocks (when
//! some replicate is measured under several conditions), the covariates and one
//! indicator per condition other than the reference. A covariate column that is
//! a linear combination of the columns before it is left out: it spans nothing
//! new, so the condition coefficients do not depend on it. A condition column
//! that is such a combination is confounded with them, and the comparison is
//! refused.

use std::collections::BTreeMap;

/// A column is a linear combination of the accepted ones when what remains of
/// it after projecting them out is below this share of its centred norm.
const ALIAS_TOLERANCE: f64 = 1e-5;

/// A covariate of the samples: one column for a numeric covariate, one
/// indicator column per level after the first for a categorical one.
#[derive(Debug, Clone, Default)]
pub struct Covariate {
    /// Its name, used in messages.
    pub name: String,
    /// Columns of one value per sample.
    pub columns: Vec<Vec<f64>>,
}

/// A design matrix of full column rank.
#[derive(Debug, Clone)]
pub struct Design {
    /// The columns, one value per sample. Covariate columns are centred and
    /// scaled to unit length, which leaves the condition coefficients as they
    /// are and makes the fit independent of the covariates' units.
    pub columns: Vec<Vec<f64>>,
    /// Index of the first condition column.
    pub first_condition: usize,
    /// The conditions other than the reference, in the order of their columns.
    pub conditions: Vec<u32>,
    /// Whether the design blocks on the replicate.
    pub paired: bool,
    /// Covariates (indices) with at least one column in the design.
    pub used: Vec<usize>,
    /// Covariates (indices) left out: constant, or fixed by earlier columns.
    pub left_out: Vec<usize>,
}

/// Why no design can test the conditions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DesignError {
    /// As many coefficients as samples, or more.
    NoResidualDf {
        /// Number of samples.
        samples: usize,
        /// Number of coefficients asked for.
        coefficients: usize,
    },
    /// A condition changes exactly together with other terms of the design.
    Confounded {
        /// The condition's code.
        condition: u32,
        /// The covariates (indices) it cannot be told apart from.
        covariates: Vec<usize>,
        /// Whether the replicates are among them.
        replicates: bool,
    },
}

impl DesignError {
    /// The message, with the caller's names for the covariates, the replicate
    /// column and the conditions.
    #[must_use]
    pub fn explain(
        &self,
        covariates: &[Covariate],
        replicate_name: &str,
        condition_names: &[String],
    ) -> String {
        match self {
            Self::NoResidualDf {
                samples,
                coefficients,
            } => format!(
                "{samples} samples leave no residual degrees of freedom for {coefficients} \
                 coefficients"
            ),
            Self::Confounded {
                condition,
                covariates: with,
                replicates,
            } => {
                let name = condition_names
                    .get(*condition as usize)
                    .map_or_else(|| condition.to_string(), Clone::clone);
                let mut others: Vec<String> =
                    with.iter().map(|&i| covariates[i].name.clone()).collect();
                if *replicates {
                    others.push(format!("{replicate_name} (the replicates)"));
                }
                format!(
                    "condition '{name}' is confounded with {}: in these samples they change \
                     together, so their effects cannot be told apart",
                    others.join(" and ")
                )
            }
        }
    }
}

/// Why a comparison could not be made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FitError {
    /// Something about the samples or the values, in words.
    Unfit(String),
    /// No design can test the conditions.
    Design(DesignError),
}

impl From<DesignError> for FitError {
    fn from(e: DesignError) -> Self {
        Self::Design(e)
    }
}

impl FitError {
    /// The message, with the names [`DesignError::explain`] takes.
    #[must_use]
    pub fn explain(
        &self,
        covariates: &[Covariate],
        replicate_name: &str,
        condition_names: &[String],
    ) -> String {
        match self {
            Self::Unfit(why) => why.clone(),
            Self::Design(e) => e.explain(covariates, replicate_name, condition_names),
        }
    }
}

/// A design that reaches the linear model has full rank; this is what is said
/// if rounding were to prove otherwise.
pub(crate) const RANK: &str = "the design is not of full rank";

/// There must be a sample of the reference and of another condition.
pub(crate) fn check_conditions(condition: &[u32], reference: u32) -> Result<(), FitError> {
    if !condition.contains(&reference) {
        return Err(FitError::Unfit(
            "no sample of the reference condition".into(),
        ));
    }
    if condition.iter().all(|&c| c == reference) {
        return Err(FitError::Unfit(
            "no sample of a condition other than the reference".into(),
        ));
    }
    Ok(())
}

/// The part of `v` outside the span of the orthonormal `basis`, added to the
/// basis (normalized) unless it is a negligible share of `v`'s length `scale`.
fn extend(basis: &mut Vec<Vec<f64>>, mut v: Vec<f64>, scale: f64) -> bool {
    // Two passes of Gram-Schmidt keep the remainder accurate.
    for _ in 0..2 {
        for q in basis.iter() {
            let along: f64 = q.iter().zip(&v).map(|(a, b)| a * b).sum();
            for (x, a) in v.iter_mut().zip(q) {
                *x -= along * a;
            }
        }
    }
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm.is_nan() || norm <= ALIAS_TOLERANCE * scale {
        return false;
    }
    for x in &mut v {
        *x /= norm;
    }
    basis.push(v);
    true
}

/// `v` less its mean.
fn centred(v: &[f64]) -> Vec<f64> {
    let mean = v.iter().sum::<f64>() / v.len() as f64;
    let mut out: Vec<f64> = v.iter().map(|x| x - mean).collect();
    // A second pass removes the rounding a large offset leaves in the mean.
    let rest = out.iter().sum::<f64>() / v.len() as f64;
    for x in &mut out {
        *x -= rest;
    }
    out
}

/// `v` centred and scaled to unit length; `None` when `v` is constant, up to
/// the rounding of values of its size.
fn standardized(v: &[f64]) -> Option<Vec<f64>> {
    let mut c = centred(v);
    let norm = c.iter().map(|x| x * x).sum::<f64>().sqrt();
    let largest = v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    if norm.is_nan() || norm <= 8.0 * f64::EPSILON * largest * (v.len() as f64).sqrt() {
        return None;
    }
    for x in &mut c {
        *x /= norm;
    }
    Some(c)
}

fn indicator(codes: &[u32], code: u32) -> Vec<f64> {
    codes
        .iter()
        .map(|&x| f64::from(u8::from(x == code)))
        .collect()
}

/// The columns accepted from a set of terms.
struct Assembled {
    columns: Vec<Vec<f64>>,
    first_condition: usize,
    used: Vec<usize>,
    left_out: Vec<usize>,
    /// Indices into the conditions of those that are aliased.
    aliased: Vec<usize>,
}

fn assemble(
    blocks: &[Vec<f64>],
    covariates: &[(usize, &Covariate)],
    conditions: &[Vec<f64>],
) -> Assembled {
    let n = conditions.first().map_or(0, Vec::len);
    let mut basis = Vec::new();
    extend(&mut basis, vec![1.0 / (n as f64).sqrt(); n], 1.0);
    let mut columns = vec![vec![1.0; n]];
    // An indicator's centred length is the scale its remainder is judged by.
    let length = |v: &[f64]| centred(v).iter().map(|x| x * x).sum::<f64>().sqrt();
    for b in blocks {
        extend(&mut basis, b.clone(), length(b));
        columns.push(b.clone());
    }
    let (mut used, mut left_out) = (Vec::new(), Vec::new());
    for &(index, covariate) in covariates {
        let mut any = false;
        for column in &covariate.columns {
            if let Some(z) = standardized(column) {
                if extend(&mut basis, z.clone(), 1.0) {
                    columns.push(z);
                    any = true;
                }
            }
        }
        if any {
            used.push(index);
        } else {
            left_out.push(index);
        }
    }
    let first_condition = columns.len();
    let mut aliased = Vec::new();
    for (k, c) in conditions.iter().enumerate() {
        if !extend(&mut basis, c.clone(), length(c)) {
            aliased.push(k);
        }
        columns.push(c.clone());
    }
    Assembled {
        columns,
        first_condition,
        used,
        left_out,
        aliased,
    }
}

/// Build the design of samples with the given condition and replicate codes.
/// There must be a sample of the reference and of at least one other condition.
///
/// # Errors
/// Returns why the conditions cannot be tested: no residual degrees of freedom,
/// or a condition confounded with the replicates or the covariates.
///
/// # Panics
/// Panics if the inputs differ in length.
pub fn design(
    condition: &[u32],
    reference: u32,
    replicate: &[u32],
    covariates: &[Covariate],
) -> Result<Design, DesignError> {
    let n = condition.len();
    assert_eq!(replicate.len(), n, "one replicate per sample");
    assert!(
        covariates
            .iter()
            .all(|c| c.columns.iter().all(|v| v.len() == n)),
        "one covariate value per sample"
    );
    let mut conds: Vec<u32> = condition
        .iter()
        .copied()
        .filter(|&c| c != reference)
        .collect();
    conds.sort_unstable();
    conds.dedup();

    // Replicates block when some replicate is measured under two conditions.
    let mut cond_of_rep: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for (&r, &c) in replicate.iter().zip(condition) {
        cond_of_rep.entry(r).or_default().push(c);
    }
    let paired = cond_of_rep
        .values()
        .any(|cs| cs.iter().any(|&c| c != cs[0]));
    let blocks: Vec<Vec<f64>> = if paired {
        cond_of_rep
            .keys()
            .skip(1)
            .map(|&r| indicator(replicate, r))
            .collect()
    } else {
        Vec::new()
    };
    let terms: Vec<(usize, &Covariate)> = covariates.iter().enumerate().collect();
    let indicators: Vec<Vec<f64>> = conds.iter().map(|&c| indicator(condition, c)).collect();

    let full = assemble(&blocks, &terms, &indicators);
    let coefficients = full.columns.len();
    if n <= coefficients - full.aliased.len() {
        return Err(DesignError::NoResidualDf {
            samples: n,
            coefficients,
        });
    }
    if let Some(&k) = full.aliased.first() {
        // Drop every term the condition stays confounded without; what is left
        // is what it is confounded with.
        let still_aliased = |b: &[Vec<f64>], t: &[(usize, &Covariate)]| {
            assemble(b, t, &indicators).aliased.contains(&k)
        };
        let mut kept: Vec<(usize, &Covariate)> = terms.clone();
        for &(index, _) in &terms {
            let without: Vec<(usize, &Covariate)> =
                kept.iter().copied().filter(|t| t.0 != index).collect();
            if still_aliased(&blocks, &without) {
                kept = without;
            }
        }
        return Err(DesignError::Confounded {
            condition: conds[k],
            covariates: kept.iter().map(|t| t.0).collect(),
            replicates: paired && !still_aliased(&[], &kept),
        });
    }
    Ok(Design {
        columns: full.columns,
        first_condition: full.first_condition,
        conditions: conds,
        paired,
        used: full.used,
        left_out: full.left_out,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numeric(name: &str, values: &[f64]) -> Covariate {
        Covariate {
            name: name.into(),
            columns: vec![values.to_vec()],
        }
    }

    #[test]
    fn unpaired_design_is_intercept_and_conditions() {
        let d = design(&[0, 0, 1, 1, 2, 2], 0, &[0, 1, 2, 3, 4, 5], &[]).unwrap();
        assert!(!d.paired);
        assert_eq!(d.first_condition, 1);
        assert_eq!(d.conditions, [1, 2]);
        assert_eq!(
            d.columns,
            [
                vec![1.0; 6],
                vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0],
                vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0]
            ]
        );
    }

    #[test]
    fn paired_design_blocks_on_the_replicate() {
        let d = design(&[0, 0, 0, 1, 1, 1], 0, &[0, 1, 2, 0, 1, 2], &[]).unwrap();
        assert!(d.paired);
        assert_eq!(d.first_condition, 3);
        assert_eq!(d.columns[1], [0.0, 1.0, 0.0, 0.0, 1.0, 0.0]);
    }

    #[test]
    fn covariates_that_add_nothing_are_left_out() {
        let condition = [0, 0, 0, 1, 1, 1];
        let replicate = [0, 1, 2, 0, 1, 2];
        let fixed_per_donor = numeric("age", &[30.0, 41.0, 52.0, 30.0, 41.0, 52.0]);
        let constant = numeric("site", &[0.1; 6]);
        let varying = numeric("batch", &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        let d = design(
            &condition,
            0,
            &replicate,
            &[fixed_per_donor, constant, varying],
        )
        .unwrap();
        assert_eq!(d.used, [2]);
        assert_eq!(d.left_out, [0, 1]);
        assert_eq!(d.first_condition, 4);
        assert_eq!(d.columns.len(), 5);
    }

    #[test]
    fn the_columns_do_not_depend_on_a_covariates_units() {
        let condition = [0, 0, 0, 0, 1, 1, 1, 1];
        let replicate = [0, 1, 2, 3, 4, 5, 6, 7];
        let age = [31.0, 45.0, 28.0, 60.0, 52.0, 39.0, 47.0, 33.0];
        let columns = |values: Vec<f64>| {
            design(&condition, 0, &replicate, &[numeric("age", &values)])
                .unwrap()
                .columns
        };
        let years = columns(age.to_vec());
        for other in [
            columns(age.iter().map(|v| v * 365.25).collect()),
            columns(age.iter().map(|v| v + 1e6).collect()),
        ] {
            for (a, b) in years.iter().flatten().zip(other.iter().flatten()) {
                assert!((a - b).abs() < 1e-12, "{a} {b}");
            }
        }
        // A nearly constant covariate on a large offset is still a covariate.
        let d = design(
            &condition,
            0,
            &replicate,
            &[numeric(
                "time",
                &[1e9, 1e9 + 1.0, 1e9, 1e9 + 2.0, 1e9, 1e9, 1e9 + 1.0, 1e9],
            )],
        )
        .unwrap();
        assert_eq!(d.used, [0]);
    }

    #[test]
    fn a_confounded_condition_is_named_with_its_cause() {
        let condition = [0, 0, 0, 1, 1, 1];
        let replicate = [0, 1, 2, 3, 4, 5];
        let harmless = numeric("age", &[30.0, 41.0, 52.0, 33.0, 46.0, 51.0]);
        let batch = numeric("batch", &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let covariates = [harmless, batch];
        let e = design(&condition, 0, &replicate, &covariates).unwrap_err();
        assert_eq!(
            e,
            DesignError::Confounded {
                condition: 1,
                covariates: vec![1],
                replicates: false
            }
        );
        let message = e.explain(&covariates, "donor", &["ctrl".into(), "stim".into()]);
        assert!(message.starts_with("condition 'stim' is confounded with batch:"));
    }

    #[test]
    fn a_condition_confounded_with_the_replicates_says_so() {
        // Donor 0 is paired between conditions 0 and 1; condition 2 has its
        // own donors, so their blocks already hold it.
        let e = design(&[0, 1, 0, 2, 2, 0], 0, &[0, 0, 1, 2, 3, 1], &[]).unwrap_err();
        assert_eq!(
            e,
            DesignError::Confounded {
                condition: 2,
                covariates: vec![],
                replicates: true
            }
        );
    }

    #[test]
    fn too_few_samples_leave_no_residual_degrees_of_freedom() {
        let e = design(&[0, 1], 0, &[0, 1], &[]).unwrap_err();
        assert_eq!(
            e,
            DesignError::NoResidualDf {
                samples: 2,
                coefficients: 2
            }
        );
        let batches = Covariate {
            name: "batch".into(),
            columns: vec![vec![0.0, 1.0, 0.0, 0.0], vec![0.0, 0.0, 1.0, 0.0]],
        };
        let e = design(&[0, 0, 1, 1], 0, &[0, 1, 2, 3], &[batches]).unwrap_err();
        assert_eq!(
            e,
            DesignError::NoResidualDf {
                samples: 4,
                coefficients: 4
            }
        );
    }
}
