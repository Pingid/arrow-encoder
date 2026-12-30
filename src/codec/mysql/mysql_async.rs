//! Glue for the `mysql_async` crate: derive an arrow schema from a prepared
//! statement and encode its rows in place.
//!
//! ```no_run
//! use arrow_encoder::Encoder;
//! use futures::TryStreamExt;
//! use mysql_async::{Conn, prelude::Queryable};
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut db = Conn::from_url("mysql://...").await?;
//! let stmt = db.prep("SELECT * FROM users WHERE age > ?").await?;
//!
//! let encoder = Encoder::from_stmt(&stmt)?;
//! let mut batches = encoder.encode_mysql_async(db.exec_stream(&stmt, (18,)).await?);
//! while let Some(batch) = batches.try_next().await? {
//!     println!("{} rows", batch.num_rows());
//! }
//! # Ok(())
//! # }
//! ```

use futures::{Stream, StreamExt};

use crate::encode::{BatchStream, Encoder};

super::common::mysql_common_adapter!(mysql_async);

impl Encoder<MysqlCodec> {
    /// Encode the rows of a query run with `mysql_async`, as returned by
    /// `exec_stream` or `query_stream`.
    pub fn encode_mysql_async<S>(
        self,
        rows: S,
    ) -> BatchStream<
        impl Codec<Row = Row, Error = MysqlErr>,
        impl Stream<Item = Result<Row, MysqlEncodeError>>,
    >
    where
        S: Stream<Item = mysql_async::Result<Row>>,
    {
        let rows = rows.map(|row| row.map_err(MysqlEncodeError::from));
        self.map_codec(|inner| RowCodec { inner }).encode_stream(rows)
    }
}
