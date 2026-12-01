//! Serving: per-request pipeline, batch scheduler, local gRPC interface, metrics and a load generator.

pub mod config;
pub mod load;
pub mod metrics;
pub mod pipeline;
pub mod rpc;
pub mod scheduler;
