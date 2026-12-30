use tenferro_tensor::Complex64;
use tenro_planewave::{Comm, ProcessGrid, SerialComm};

#[test]
fn simulated_collectives_work_for_one_two_three_ranks_and_changing_lengths() {
    for ranks in 1..=3usize {
        let results = ProcessGrid::run_simulated(ranks, 1, move |grid| {
            let comm = grid.column();
            let rank = comm.rank();
            comm.barrier()?;
            let mut data = vec![
                rank as f64 * 10.0 + 1.0,
                rank as f64 * 10.0 + 2.0,
                rank as f64 * 10.0 + 3.0,
            ];
            comm.all_reduce_sum_f64(&mut data)?;
            let expected3: Vec<f64> = (1..=3)
                .map(|i| (0..ranks).map(|r| r as f64 * 10.0 + i as f64).sum())
                .collect();
            assert_eq!(data, expected3, "length 3 reduction on {ranks} ranks");

            // Changing the length between calls must clear the old slots.
            let mut data2 = vec![rank as f64 + 0.5, -(rank as f64)];
            comm.all_reduce_sum_f64(&mut data2)?;
            let expected2 = vec![
                (0..ranks).map(|r| r as f64 + 0.5).sum::<f64>(),
                (0..ranks).map(|r| -(r as f64)).sum::<f64>(),
            ];
            assert_eq!(data2, expected2, "length 2 reduction on {ranks} ranks");

            let mut data3_again = vec![1.0, 2.0, 3.0];
            comm.all_reduce_sum_f64(&mut data3_again)?;
            assert_eq!(
                data3_again,
                vec![ranks as f64, 2.0 * ranks as f64, 3.0 * ranks as f64]
            );

            let max = comm.all_reduce_max_f64(rank as f64)?;
            assert_eq!(max, (ranks - 1) as f64);

            let send_counts = vec![1usize; ranks];
            let send_displs: Vec<usize> = (0..ranks).collect();
            let recv_counts = vec![1usize; ranks];
            let recv_displs: Vec<usize> = (0..ranks).collect();
            let send_c: Vec<Complex64> = (0..ranks)
                .map(|dst| Complex64::new((rank * 10 + dst) as f64, (rank as f64) - dst as f64))
                .collect();
            let mut recv_c = vec![Complex64::new(0.0, 0.0); ranks];
            comm.all_to_all_v_c64(
                &send_c,
                &send_counts,
                &send_displs,
                &mut recv_c,
                &recv_counts,
                &recv_displs,
            )?;
            for (src, value) in recv_c.iter().enumerate() {
                assert_eq!(
                    *value,
                    Complex64::new((src * 10 + rank) as f64, (src as f64) - rank as f64)
                );
            }
            let send_f: Vec<f64> = (0..ranks).map(|dst| (rank * 10 + dst) as f64).collect();
            let mut recv_f = vec![0.0f64; ranks];
            comm.all_to_all_v_f64(
                &send_f,
                &send_counts,
                &send_displs,
                &mut recv_f,
                &recv_counts,
                &recv_displs,
            )?;
            for (src, value) in recv_f.iter().enumerate() {
                assert_eq!(*value, (src * 10 + rank) as f64);
            }
            Ok((rank, data, data2, data3_again))
        })
        .unwrap();
        assert_eq!(results.len(), ranks);
        for i in 1..results.len() {
            assert_eq!(results[i].1, results[0].1);
            assert_eq!(results[i].2, results[0].2);
            assert_eq!(results[i].3, results[0].3);
        }
    }
}

#[test]
fn serial_comm_collectives() {
    let comm = SerialComm;
    let mut data = [1.5, -2.0, 3.0];
    comm.all_reduce_sum_f64(&mut data).unwrap();
    assert_eq!(data, [1.5, -2.0, 3.0]);
    assert_eq!(comm.all_reduce_max_f64(4.5).unwrap(), 4.5);
    comm.barrier().unwrap();
    let mut recv = [Complex64::new(0.0, 0.0); 2];
    comm.all_to_all_v_c64(
        &[Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)],
        &[2],
        &[0],
        &mut recv,
        &[2],
        &[0],
    )
    .unwrap();
    assert_eq!(recv[0], Complex64::new(1.0, 2.0));
    assert_eq!(recv[1], Complex64::new(3.0, 4.0));
}
