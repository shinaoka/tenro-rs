//! Communicator abstraction: serial (1 rank), in-process simulated multi-rank
//! (for testing without MPI), and optional real MPI (`--features mpi`).

use std::sync::{Arc, Barrier, Mutex};

use num_complex::Complex64;

use crate::error::FftBenchError;

/// Minimal collective communication interface needed by the FFT benchmark.
pub trait Comm {
    /// Rank index in `0..self.size()`.
    fn rank(&self) -> usize;

    /// Total number of ranks in the communicator.
    fn size(&self) -> usize;

    /// Collective barrier across all ranks.
    fn barrier(&self) -> Result<(), FftBenchError>;

    /// Variable-count all-to-all exchange (`MPI_Alltoallv`) of `Complex64`.
    fn all_to_all_v(
        &self,
        send: &[Complex64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [Complex64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), FftBenchError>;

    /// Global maximum of an `f64` across all ranks (for synchronized wall timings).
    fn all_reduce_max_f64(&self, value: f64) -> Result<f64, FftBenchError>;
}

/// Single-rank communicator with no MPI dependency.
#[derive(Clone, Copy, Debug, Default)]
pub struct SerialComm;

impl Comm for SerialComm {
    fn rank(&self) -> usize {
        0
    }

    fn size(&self) -> usize {
        1
    }

    fn barrier(&self) -> Result<(), FftBenchError> {
        Ok(())
    }

    fn all_to_all_v(
        &self,
        send: &[Complex64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [Complex64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), FftBenchError> {
        if send_counts.len() != 1
            || send_displs.len() != 1
            || recv_counts.len() != 1
            || recv_displs.len() != 1
        {
            return Err(FftBenchError::Mpi(
                "SerialComm expects count/displacement slices of length 1".into(),
            ));
        }
        let sc = send_counts[0];
        let rc = recv_counts[0];
        if sc != rc {
            return Err(FftBenchError::Mpi(format!(
                "SerialComm count mismatch: send {sc} != recv {rc}"
            )));
        }
        let sd = send_displs[0];
        let rd = recv_displs[0];
        recv[rd..rd + rc].copy_from_slice(&send[sd..sd + sc]);
        Ok(())
    }

    fn all_reduce_max_f64(&self, value: f64) -> Result<f64, FftBenchError> {
        Ok(value)
    }
}

/// Shared backing state for an in-process simulated multi-rank communicator.
struct SimulatedState {
    nranks: usize,
    barrier: Barrier,
    /// `mailboxes[src][dst]` holds the slice sent from `src` to `dst`.
    mailboxes: Vec<Vec<Mutex<Vec<Complex64>>>>,
    /// Shared slot for `all_reduce_max_f64`.
    reduce_slots: Mutex<Vec<f64>>,
}

/// In-process simulated multi-rank communicator backed by OS threads.
///
/// Allows testing arbitrary rank counts (including uneven G and band counts and
/// `nranks > n_bands`) without an MPI installation.
#[derive(Clone)]
pub struct SimulatedComm {
    rank: usize,
    state: Arc<SimulatedState>,
}

impl SimulatedComm {
    /// Create a group of `nranks` paired simulated communicators (one per thread).
    pub fn group(nranks: usize) -> Result<Vec<Self>, FftBenchError> {
        if nranks == 0 {
            return Err(FftBenchError::InvalidRankCount(nranks));
        }
        let mut mailboxes = Vec::with_capacity(nranks);
        for _ in 0..nranks {
            let mut row = Vec::with_capacity(nranks);
            for _ in 0..nranks {
                row.push(Mutex::new(Vec::new()));
            }
            mailboxes.push(row);
        }
        let state = Arc::new(SimulatedState {
            nranks,
            barrier: Barrier::new(nranks),
            mailboxes,
            reduce_slots: Mutex::new(vec![f64::NEG_INFINITY; nranks]),
        });
        Ok((0..nranks)
            .map(|rank| Self {
                rank,
                state: Arc::clone(&state),
            })
            .collect())
    }
}

impl Comm for SimulatedComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.state.nranks
    }

    fn barrier(&self) -> Result<(), FftBenchError> {
        self.state.barrier.wait();
        Ok(())
    }

    fn all_to_all_v(
        &self,
        send: &[Complex64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [Complex64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), FftBenchError> {
        let p = self.state.nranks;
        if send_counts.len() != p
            || send_displs.len() != p
            || recv_counts.len() != p
            || recv_displs.len() != p
        {
            return Err(FftBenchError::Mpi(format!(
                "SimulatedComm expects count/displacement slices of length {p}"
            )));
        }

        // Phase 1: deposit outgoing chunks into mailboxes.
        for dst in 0..p {
            let count = send_counts[dst];
            let displ = send_displs[dst];
            let mut slot = self.state.mailboxes[self.rank][dst]
                .lock()
                .map_err(|_| FftBenchError::Mpi("simulated mailbox mutex poisoned".into()))?;
            slot.clear();
            slot.extend_from_slice(&send[displ..displ + count]);
        }
        self.state.barrier.wait();

        // Phase 2: pull incoming chunks from every source rank.
        // Record any count mismatch and still reach the second barrier so
        // sibling simulated ranks never hang waiting on this thread.
        let mut mismatch_err: Option<FftBenchError> = None;
        for src in 0..p {
            let count = recv_counts[src];
            let displ = recv_displs[src];
            let slot = self.state.mailboxes[src][self.rank]
                .lock()
                .map_err(|_| FftBenchError::Mpi("simulated mailbox mutex poisoned".into()))?;
            if slot.len() != count {
                if mismatch_err.is_none() {
                    mismatch_err = Some(FftBenchError::Mpi(format!(
                        "SimulatedComm rank {} expected {} elements from rank {}, got {}",
                        self.rank,
                        count,
                        src,
                        slot.len()
                    )));
                }
                continue;
            }
            if mismatch_err.is_none() {
                recv[displ..displ + count].copy_from_slice(&slot);
            }
        }
        self.state.barrier.wait();
        if let Some(err) = mismatch_err {
            return Err(err);
        }
        Ok(())
    }

    fn all_reduce_max_f64(&self, value: f64) -> Result<f64, FftBenchError> {
        {
            let mut slots = self
                .state
                .reduce_slots
                .lock()
                .map_err(|_| FftBenchError::Mpi("simulated reduce mutex poisoned".into()))?;
            slots[self.rank] = value;
        }
        self.state.barrier.wait();
        let max_val = {
            let slots = self
                .state
                .reduce_slots
                .lock()
                .map_err(|_| FftBenchError::Mpi("simulated reduce mutex poisoned".into()))?;
            slots.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        };
        self.state.barrier.wait();
        Ok(max_val)
    }
}

/// Real MPI communicator wrapper (`--features mpi`).
#[cfg(feature = "mpi")]
pub struct MpiComm<'a, C: mpi::traits::Communicator> {
    comm: &'a C,
    rank: usize,
    size: usize,
}

#[cfg(feature = "mpi")]
impl<'a, C: mpi::traits::Communicator> MpiComm<'a, C> {
    /// Wrap an existing `mpi::traits::Communicator`.
    pub fn new(comm: &'a C) -> Result<Self, FftBenchError> {
        let size = usize::try_from(comm.size())
            .map_err(|_| FftBenchError::Mpi(format!("negative MPI size {}", comm.size())))?;
        let rank = usize::try_from(comm.rank())
            .map_err(|_| FftBenchError::Mpi(format!("negative MPI rank {}", comm.rank())))?;
        Ok(Self { comm, rank, size })
    }
}

#[cfg(feature = "mpi")]
impl<C: mpi::traits::Communicator> Comm for MpiComm<'_, C> {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.size
    }

    fn barrier(&self) -> Result<(), FftBenchError> {
        use mpi::collective::CommunicatorCollectives;
        self.comm.barrier();
        Ok(())
    }

    fn all_to_all_v(
        &self,
        send: &[Complex64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [Complex64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), FftBenchError> {
        use mpi::{
            Count,
            collective::CommunicatorCollectives,
            datatype::{Partition, PartitionMut},
        };
        let to_counts = |xs: &[usize], label: &str| -> Result<Vec<Count>, FftBenchError> {
            xs.iter()
                .map(|&v| {
                    Count::try_from(v).map_err(|_| {
                        FftBenchError::Mpi(format!("{label} value {v} exceeds MPI Count"))
                    })
                })
                .collect()
        };
        let sc = to_counts(send_counts, "send_count")?;
        let sd = to_counts(send_displs, "send_displ")?;
        let rc = to_counts(recv_counts, "recv_count")?;
        let rd = to_counts(recv_displs, "recv_displ")?;
        let send_part = Partition::new(send, sc, sd);
        let mut recv_part = PartitionMut::new(recv, rc, rd);
        self.comm
            .all_to_all_varcount_into(&send_part, &mut recv_part);
        Ok(())
    }

    fn all_reduce_max_f64(&self, value: f64) -> Result<f64, FftBenchError> {
        use mpi::collective::{CommunicatorCollectives, SystemOperation};
        let mut out = 0.0_f64;
        self.comm
            .all_reduce_into(&value, &mut out, SystemOperation::max());
        Ok(out)
    }
}
