// Select Arrow crate version via features and expose it as `arrow`
// Only one Arrow version feature should be enabled
#[cfg(any(
    all(
        feature = "arrow-54",
        any(
            feature = "arrow-55",
            feature = "arrow-56",
            feature = "arrow-57",
            feature = "arrow-58",
            feature = "arrow-59",
            feature = "arrow-60",
        )
    ),
    all(
        feature = "arrow-55",
        any(
            feature = "arrow-56",
            feature = "arrow-57",
            feature = "arrow-58",
            feature = "arrow-59",
            feature = "arrow-60",
        )
    ),
    all(
        feature = "arrow-56",
        any(
            feature = "arrow-57",
            feature = "arrow-58",
            feature = "arrow-59",
            feature = "arrow-60",
        )
    ),
    all(
        feature = "arrow-57",
        any(
            feature = "arrow-58",
            feature = "arrow-59",
            feature = "arrow-60",
        )
    ),
    all(
        feature = "arrow-58",
        any(
            feature = "arrow-59",
            feature = "arrow-60",
        )
    ),
    all(feature = "arrow-59", feature = "arrow-60"),
))]
compile_error!("The 'arrow-*' version features are mutually exclusive; enable exactly one");

#[cfg(not(any(
    feature = "arrow-54",
    feature = "arrow-55",
    feature = "arrow-56",
    feature = "arrow-57",
    feature = "arrow-58",
    feature = "arrow-59",
    feature = "arrow-60",
)))]
compile_error!("Enable exactly one Arrow version feature, 'arrow-54' through 'arrow-60'");

#[cfg(feature = "arrow-54")]
pub use arrow_v54::*;
#[cfg(feature = "arrow-55")]
pub use arrow_v55::*;
#[cfg(feature = "arrow-56")]
pub use arrow_v56::*;
#[cfg(feature = "arrow-57")]
pub use arrow_v57::*;
#[cfg(feature = "arrow-58")]
pub use arrow_v58::*;
#[cfg(feature = "arrow-59")]
pub use arrow_v59::*;
#[cfg(feature = "arrow-60")]
pub use arrow_v60::*;
