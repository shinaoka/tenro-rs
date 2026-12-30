//! Communicators and the two-dimensional process grid of a k group.
//!
//! A k group has `P_G` ranks along G and `P_b` ranks along bands. The ranks with
//! the same bands form a process column (`column`, size `P_G`); the ranks with
//! the same G vectors form a row (`row`, size `P_b`).

use std::sync::{Arc, Barrier, Mutex};
use std::thread;

use tenferro_tensor::Complex64;

use crate::error::PlanewaveError;

/// Minimal collective interface shared by one rank, simulated ranks and MPI.
pub trait Comm {
    /// Rank index in `0..self.size()`.
    fn rank(&self) -> usize;

    /// Number of ranks.
    fn size(&self) -> usize;

    /// Collective barrier.
    fn barrier(&self) -> Result<(), PlanewaveError>;

    /// Variable-count all-to-all of complex coefficients.
    #[allow(clippy::too_many_arguments)]
    fn all_to_all_v_c64(
        &self,
        send: &[Complex64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [Complex64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), PlanewaveError>;

    /// Variable-count all-to-all of real values.
    #[allow(clippy::too_many_arguments)]
    fn all_to_all_v_f64(
        &self,
        send: &[f64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [f64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), PlanewaveError>;

    /// Sum a per-rank slice of equal length into every rank's slice.
    ///
    /// The result must have the same bits on every rank and in every run with
    /// the same ranks and threads; the reduction order is fixed by the
    /// implementation.
    fn all_reduce_sum_f64(&self, data: &mut [f64]) -> Result<(), PlanewaveError>;

    /// Maximum of one value over all ranks.
    fn all_reduce_max_f64(&self, value: f64) -> Result<f64, PlanewaveError>;
}

/// Single-rank communicator.
#[derive(Clone, Copy, Debug, Default)]
pub struct SerialComm;

impl Comm for SerialComm {
    fn rank(&self) -> usize {
        0
    }

    fn size(&self) -> usize {
        1
    }

    fn barrier(&self) -> Result<(), PlanewaveError> {
        Ok(())
    }

    fn all_to_all_v_c64(
        &self,
        send: &[Complex64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [Complex64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), PlanewaveError> {
        check_all_to_all(
            send.len(),
            send_counts,
            send_displs,
            recv.len(),
            recv_counts,
            recv_displs,
            1,
        )?;
        let count = send_counts[0];
        if recv_counts[0] != count {
            return Err(PlanewaveError::Comm {
                what: "send and receive counts differ on one rank",
            });
        }
        let sd = send_displs[0];
        let rd = recv_displs[0];
        recv[rd..rd + count].copy_from_slice(&send[sd..sd + count]);
        Ok(())
    }

    fn all_to_all_v_f64(
        &self,
        send: &[f64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [f64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), PlanewaveError> {
        check_all_to_all(
            send.len(),
            send_counts,
            send_displs,
            recv.len(),
            recv_counts,
            recv_displs,
            1,
        )?;
        let count = send_counts[0];
        if recv_counts[0] != count {
            return Err(PlanewaveError::Comm {
                what: "send and receive counts differ on one rank",
            });
        }
        let sd = send_displs[0];
        let rd = recv_displs[0];
        recv[rd..rd + count].copy_from_slice(&send[sd..sd + count]);
        Ok(())
    }

    fn all_reduce_sum_f64(&self, _data: &mut [f64]) -> Result<(), PlanewaveError> {
        Ok(())
    }

    fn all_reduce_max_f64(&self, value: f64) -> Result<f64, PlanewaveError> {
        Ok(value)
    }
}

fn check_all_to_all(
    send_len: usize,
    send_counts: &[usize],
    send_displs: &[usize],
    recv_len: usize,
    recv_counts: &[usize],
    recv_displs: &[usize],
    size: usize,
) -> Result<(), PlanewaveError> {
    if send_counts.len() != size
        || send_displs.len() != size
        || recv_counts.len() != size
        || recv_displs.len() != size
    {
        return Err(PlanewaveError::Comm {
            what: "all_to_all count or displacement slice length differs from communicator size",
        });
    }
    for peer in 0..size {
        let send_end =
            send_displs[peer]
                .checked_add(send_counts[peer])
                .ok_or(PlanewaveError::Comm {
                    what: "all_to_all send displacement overflows",
                })?;
        if send_end > send_len {
            return Err(PlanewaveError::Comm {
                what: "all_to_all send range exceeds the send buffer",
            });
        }
        let recv_end =
            recv_displs[peer]
                .checked_add(recv_counts[peer])
                .ok_or(PlanewaveError::Comm {
                    what: "all_to_all receive displacement overflows",
                })?;
        if recv_end > recv_len {
            return Err(PlanewaveError::Comm {
                what: "all_to_all receive range exceeds the receive buffer",
            });
        }
    }
    Ok(())
}

struct SimulatedGroup {
    size: usize,
    barrier: Barrier,
    mailboxes_c64: Vec<Vec<Mutex<Vec<Complex64>>>>,
    mailboxes_f64: Vec<Vec<Mutex<Vec<f64>>>>,
    reduce_sum: Mutex<Vec<Vec<f64>>>,
    reduce_sum_len: Mutex<Vec<Option<usize>>>,
    reduce_max: Mutex<Vec<f64>>,
}

impl SimulatedGroup {
    fn new(size: usize) -> Arc<Self> {
        let mut mailboxes_c64 = Vec::with_capacity(size);
        let mut mailboxes_f64 = Vec::with_capacity(size);
        for _ in 0..size {
            let mut row_c64 = Vec::with_capacity(size);
            let mut row_f64 = Vec::with_capacity(size);
            for _ in 0..size {
                row_c64.push(Mutex::new(Vec::new()));
                row_f64.push(Mutex::new(Vec::new()));
            }
            mailboxes_c64.push(row_c64);
            mailboxes_f64.push(row_f64);
        }
        Arc::new(Self {
            size,
            barrier: Barrier::new(size),
            mailboxes_c64,
            mailboxes_f64,
            reduce_sum: Mutex::new(vec![Vec::new(); size]),
            reduce_sum_len: Mutex::new(vec![None; size]),
            reduce_max: Mutex::new(vec![f64::NEG_INFINITY; size]),
        })
    }
}

/// In-process communicator handle for one rank of a simulated group.
#[derive(Clone)]
pub struct SimulatedComm {
    rank: usize,
    group: Arc<SimulatedGroup>,
}

impl SimulatedComm {
    fn new(rank: usize, group: Arc<SimulatedGroup>) -> Self {
        Self { rank, group }
    }
}

impl Comm for SimulatedComm {
    fn rank(&self) -> usize {
        self.rank
    }

    fn size(&self) -> usize {
        self.group.size
    }

    fn barrier(&self) -> Result<(), PlanewaveError> {
        self.group.barrier.wait();
        Ok(())
    }

    fn all_to_all_v_c64(
        &self,
        send: &[Complex64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [Complex64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), PlanewaveError> {
        let size = self.group.size;
        check_all_to_all(
            send.len(),
            send_counts,
            send_displs,
            recv.len(),
            recv_counts,
            recv_displs,
            size,
        )?;
        for dst in 0..size {
            let count = send_counts[dst];
            let displ = send_displs[dst];
            let mut slot = self.group.mailboxes_c64[self.rank][dst]
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated mailbox mutex poisoned",
                })?;
            slot.clear();
            slot.extend_from_slice(&send[displ..displ + count]);
        }
        self.group.barrier.wait();
        let mut first_error = None;
        for src in 0..size {
            let count = recv_counts[src];
            let displ = recv_displs[src];
            let slot = self.group.mailboxes_c64[src][self.rank]
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated mailbox mutex poisoned",
                })?;
            if slot.len() != count {
                if first_error.is_none() {
                    first_error = Some(PlanewaveError::Comm {
                        what: "simulated all_to_all count mismatch",
                    });
                }
                continue;
            }
            if first_error.is_none() {
                recv[displ..displ + count].copy_from_slice(&slot);
            }
        }
        self.group.barrier.wait();
        if let Some(error) = first_error {
            return Err(error);
        }
        Ok(())
    }

    fn all_to_all_v_f64(
        &self,
        send: &[f64],
        send_counts: &[usize],
        send_displs: &[usize],
        recv: &mut [f64],
        recv_counts: &[usize],
        recv_displs: &[usize],
    ) -> Result<(), PlanewaveError> {
        let size = self.group.size;
        check_all_to_all(
            send.len(),
            send_counts,
            send_displs,
            recv.len(),
            recv_counts,
            recv_displs,
            size,
        )?;
        for dst in 0..size {
            let count = send_counts[dst];
            let displ = send_displs[dst];
            let mut slot = self.group.mailboxes_f64[self.rank][dst]
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated mailbox mutex poisoned",
                })?;
            slot.clear();
            slot.extend_from_slice(&send[displ..displ + count]);
        }
        self.group.barrier.wait();
        let mut first_error = None;
        for src in 0..size {
            let count = recv_counts[src];
            let displ = recv_displs[src];
            let slot = self.group.mailboxes_f64[src][self.rank]
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated mailbox mutex poisoned",
                })?;
            if slot.len() != count {
                if first_error.is_none() {
                    first_error = Some(PlanewaveError::Comm {
                        what: "simulated all_to_all count mismatch",
                    });
                }
                continue;
            }
            if first_error.is_none() {
                recv[displ..displ + count].copy_from_slice(&slot);
            }
        }
        self.group.barrier.wait();
        if let Some(error) = first_error {
            return Err(error);
        }
        Ok(())
    }

    fn all_reduce_sum_f64(&self, data: &mut [f64]) -> Result<(), PlanewaveError> {
        // Announce this rank's length first, so all ranks agree on whether the
        // call is well formed before touching the shared slots.
        {
            let mut lengths =
                self.group
                    .reduce_sum_len
                    .lock()
                    .map_err(|_| PlanewaveError::Comm {
                        what: "simulated reduce mutex poisoned",
                    })?;
            lengths[self.rank] = Some(data.len());
        }
        self.group.barrier.wait();
        let agreed = {
            let lengths = self
                .group
                .reduce_sum_len
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated reduce mutex poisoned",
                })?;
            let first = lengths[0];
            if first.is_some() && lengths.iter().all(|&len| len == first) {
                first
            } else {
                None
            }
        };
        if agreed != Some(data.len()) {
            return Err(PlanewaveError::Comm {
                what: "all_reduce_sum_f64 length differs between ranks",
            });
        }
        // Drop stale slots from a previous call of a different length. All ranks
        // clear before the next barrier, so no rank can overwrite a fresh slot.
        let stale = {
            let slots = self
                .group
                .reduce_sum
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated reduce mutex poisoned",
                })?;
            slots
                .iter()
                .any(|slot| !slot.is_empty() && slot.len() != data.len())
        };
        if stale {
            let mut slots = self
                .group
                .reduce_sum
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated reduce mutex poisoned",
                })?;
            for slot in slots.iter_mut() {
                slot.clear();
            }
        }
        self.group.barrier.wait();
        {
            let mut slots = self
                .group
                .reduce_sum
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated reduce mutex poisoned",
                })?;
            if slots[self.rank].len() != data.len() {
                slots[self.rank] = data.to_vec();
            } else {
                slots[self.rank].copy_from_slice(data);
            }
        }
        self.group.barrier.wait();
        let sum = {
            let slots = self
                .group
                .reduce_sum
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated reduce mutex poisoned",
                })?;
            let mut out = vec![0.0f64; data.len()];
            for slot in slots.iter() {
                if slot.len() != data.len() {
                    return Err(PlanewaveError::Comm {
                        what: "all_reduce_sum_f64 length differs between ranks",
                    });
                }
                for (dst, &value) in out.iter_mut().zip(slot.iter()) {
                    *dst += value;
                }
            }
            out
        };
        data.copy_from_slice(&sum);
        self.group.barrier.wait();
        Ok(())
    }

    fn all_reduce_max_f64(&self, value: f64) -> Result<f64, PlanewaveError> {
        let size = self.group.size;
        {
            let mut slots = self
                .group
                .reduce_max
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated reduce mutex poisoned",
                })?;
            slots[self.rank] = value;
        }
        self.group.barrier.wait();
        let max_value = {
            let slots = self
                .group
                .reduce_max
                .lock()
                .map_err(|_| PlanewaveError::Comm {
                    what: "simulated reduce mutex poisoned",
                })?;
            let mut out = f64::NEG_INFINITY;
            for &slot in slots.iter().take(size) {
                if slot > out {
                    out = slot;
                }
            }
            out
        };
        self.group.barrier.wait();
        Ok(max_value)
    }
}

/// Process grid of a k group: `P_G` ranks along G and `P_b` ranks along bands.
pub struct ProcessGrid {
    row: Arc<dyn Comm>,
    column: Arc<dyn Comm>,
}

impl std::fmt::Debug for ProcessGrid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProcessGrid")
            .field("pg", &self.pg())
            .field("pb", &self.pb())
            .field("rank_g", &self.rank_g())
            .field("rank_b", &self.rank_b())
            .finish()
    }
}

impl ProcessGrid {
    /// Build a grid from the row communicator (size `P_b`, varies bands) and the
    /// column communicator (size `P_G`, varies G).
    // ProcessGrid holds `Arc<dyn Comm>` without Send + Sync so MPI handles fit
    // (rsmpi-rt declares neither); the Arc is never sent across threads.
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn new(row: Arc<dyn Comm>, column: Arc<dyn Comm>) -> Result<Arc<Self>, PlanewaveError> {
        if row.size() == 0 || column.size() == 0 {
            return Err(PlanewaveError::InvalidGrid {
                what: "communicator size must be at least 1",
            });
        }
        if row.rank() >= row.size() {
            return Err(PlanewaveError::InvalidRank {
                rank: row.rank(),
                size: row.size(),
            });
        }
        if column.rank() >= column.size() {
            return Err(PlanewaveError::InvalidRank {
                rank: column.rank(),
                size: column.size(),
            });
        }
        Ok(Arc::new(Self { row, column }))
    }

    /// Serial `1 x 1` grid.
    // Same non-Send reason as `ProcessGrid::new`.
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn serial() -> Arc<Self> {
        Arc::new(Self {
            row: Arc::new(SerialComm),
            column: Arc::new(SerialComm),
        })
    }

    /// Run `f` on one thread per rank of a simulated `P_G x P_b` grid.
    ///
    /// Each thread builds its own `ProcessGrid`; no grid or wavefunction crosses
    /// a thread, and only plain data (`R: Send`) is returned.
    // Same non-Send reason as `ProcessGrid::new`; each grid is built inside its
    // own rank thread.
    #[allow(clippy::arc_with_non_send_sync)]
    pub fn run_simulated<R, F>(p_g: usize, p_b: usize, f: F) -> Result<Vec<R>, PlanewaveError>
    where
        R: Send,
        F: Fn(Arc<ProcessGrid>) -> Result<R, PlanewaveError> + Send + Sync,
    {
        if p_g == 0 || p_b == 0 {
            return Err(PlanewaveError::InvalidGrid {
                what: "P_G and P_b must be at least 1",
            });
        }
        let nranks = p_g.checked_mul(p_b).ok_or(PlanewaveError::InvalidGrid {
            what: "rank count overflows",
        })?;
        let row_groups: Vec<Arc<SimulatedGroup>> =
            (0..p_g).map(|_| SimulatedGroup::new(p_b)).collect();
        let column_groups: Vec<Arc<SimulatedGroup>> =
            (0..p_b).map(|_| SimulatedGroup::new(p_g)).collect();
        let results: Vec<Result<R, PlanewaveError>> = thread::scope(|scope| {
            let mut handles = Vec::with_capacity(nranks);
            for (rank_g, row_group) in row_groups.iter().enumerate() {
                for (rank_b, column_group) in column_groups.iter().enumerate() {
                    let row_group = Arc::clone(row_group);
                    let column_group = Arc::clone(column_group);
                    let f_ref = &f;
                    handles.push(scope.spawn(move || {
                        let row: Arc<dyn Comm> = Arc::new(SimulatedComm::new(rank_b, row_group));
                        let column: Arc<dyn Comm> =
                            Arc::new(SimulatedComm::new(rank_g, column_group));
                        let grid = ProcessGrid::new(row, column)?;
                        f_ref(grid)
                    }));
                }
            }
            handles
                .into_iter()
                .map(|handle| {
                    handle.join().unwrap_or_else(|_| {
                        Err(PlanewaveError::Comm {
                            what: "simulated rank thread panicked",
                        })
                    })
                })
                .collect()
        });
        results.into_iter().collect()
    }

    /// Number of ranks along G (`P_G`).
    pub fn pg(&self) -> usize {
        self.column.size()
    }

    /// Number of ranks along bands (`P_b`).
    pub fn pb(&self) -> usize {
        self.row.size()
    }

    /// Rank along G (`0..P_G`).
    pub fn rank_g(&self) -> usize {
        self.column.rank()
    }

    /// Rank along bands (`0..P_b`).
    pub fn rank_b(&self) -> usize {
        self.row.rank()
    }

    /// Row communicator (size `P_b`, varies bands).
    pub fn row(&self) -> &Arc<dyn Comm> {
        &self.row
    }

    /// Column communicator (size `P_G`, varies G).
    pub fn column(&self) -> &Arc<dyn Comm> {
        &self.column
    }
}
