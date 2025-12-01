// Select Arrow crate version via features and expose it as `arrow`
// Only one Arrow version feature should be enabled
#[cfg(any(
    all(feature = "arrow-54", feature = "arrow-55"),
    all(feature = "arrow-54", feature = "arrow-56"),
    all(feature = "arrow-55", feature = "arrow-56"),
))]
compile_error!("Features 'arrow-54', 'arrow-55' and 'arrow-56' are mutually exclusive");

#[cfg(feature = "arrow-54")]
extern crate arrow_v54 as arrow;
#[cfg(feature = "arrow-55")]
extern crate arrow_v55 as arrow;

#[cfg(feature = "arrow-56")]
extern crate arrow_v56 as arrow;

mod core;
pub mod v2;
pub mod v3;

#[cfg(feature = "json")]
mod json;
#[cfg(feature = "json")]
pub use json::*;
