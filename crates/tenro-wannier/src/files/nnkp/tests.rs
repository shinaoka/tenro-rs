use std::io::Cursor;

use super::read_nnkp;
use crate::{ParseErrorKind, WannierError};

const SAMPLE: &str = "\
File written by test
calc_only_A : F
begin real_lattice
 5.0 0.0 0.0
 0.0 5.0 0.0
 0.0 0.0 5.0
end real_lattice
begin recip_lattice
 1.25 0.0 0.0
 0.0 1.25 0.0
 0.0 0.0 1.25
end recip_lattice
begin kpoints
2
 0.0 0.0 0.0
 0.5 0.0 0.0
end kpoints
begin projections
2
 0.0 0.0 0.0 0 1 1
 0.0 0.0 1.0 1.0 0.0 0.0 2.0
 0.5 0.5 0.5 1 2 1
 0.0 1.0 0.0 0.0 0.0 1.0 1.5
end projections
begin nnkpts
2
1 2 0 0 0
1 1 1 0 0
2 1 0 0 0
2 2 -1 0 0
end nnkpts
begin exclude_bands
2
1
3
end exclude_bands
begin auto_projections
2
0
end auto_projections
";

#[test]
fn nnkp_reads_all_documented_blocks() {
    let nnkp = read_nnkp(Cursor::new(SAMPLE)).unwrap();
    assert_eq!(nnkp.comment, "File written by test");
    assert!(!nnkp.calc_only_a);
    assert_eq!(nnkp.real_lattice[0], [5.0, 0.0, 0.0]);
    assert_eq!(nnkp.recip_lattice[2], [0.0, 0.0, 1.25]);
    assert_eq!(nnkp.kpoints, vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]);
    assert_eq!(nnkp.projections.len(), 2);
    assert_eq!(nnkp.projections[1].centre, [0.5, 0.5, 0.5]);
    assert_eq!(nnkp.projections[1].l, 1);
    assert_eq!(nnkp.projections[1].mr, 2);
    assert_eq!(nnkp.projections[1].z_axis, [0.0, 1.0, 0.0]);
    assert_eq!(nnkp.projections[1].x_axis, [0.0, 0.0, 1.0]);
    assert_eq!(nnkp.projections[1].zona, 1.5);
    assert_eq!(nnkp.nntot, 2);
    assert_eq!(nnkp.links.len(), 4);
    assert_eq!(nnkp.links[0].k, 0);
    assert_eq!(nnkp.links[0].neighbor, 1);
    assert_eq!(nnkp.links[0].g, [0, 0, 0]);
    assert_eq!(nnkp.links[2].g, [0, 0, 0]);
    assert_eq!(nnkp.links[3].g, [-1, 0, 0]);
    assert_eq!(nnkp.exclude_bands, vec![0, 2]);
    let auto = nnkp.auto_projections.unwrap();
    assert_eq!(auto.num_projections, 2);
    assert_eq!(auto.reserved_flag, 0);
}

#[test]
fn nnkp_reads_spinor_projections_and_true_keyword() {
    let text = "\
comment
calc_only_A : T
begin real_lattice
 1 0 0
 0 1 0
 0 0 1
end real_lattice
begin recip_lattice
 1 0 0
 0 1 0
 0 0 1
end recip_lattice
begin kpoints
1
 0 0 0
end kpoints
begin spinor_projections
1
 0.0 0.0 0.0 0 1 1
 0.0 0.0 1.0 1.0 0.0 0.0 2.0
 1 0.0 0.0 1.0
end spinor_projections
";
    let nnkp = read_nnkp(Cursor::new(text)).unwrap();
    assert!(nnkp.calc_only_a);
    assert_eq!(nnkp.spinor_projections.len(), 1);
    assert_eq!(nnkp.spinor_projections[0].spin, 1);
    assert_eq!(nnkp.spinor_projections[0].quant_axis, [0.0, 0.0, 1.0]);
    assert_eq!(nnkp.spinor_projections[0].projection.zona, 2.0);
}

#[test]
fn nnkp_reports_missing_and_inconsistent_blocks() {
    let missing = "comment\nbegin kpoints\n1\n0 0 0\nend kpoints\n";
    match read_nnkp(Cursor::new(missing)) {
        Err(WannierError::Parse { file, kind, .. }) => {
            assert_eq!(file, "nnkp");
            assert_eq!(kind, ParseErrorKind::MissingBlock("real_lattice"));
        }
        other => panic!("expected missing block, got {other:?}"),
    }

    let wrong_count = "\
comment
begin real_lattice
 1 0 0
 0 1 0
 0 0 1
end real_lattice
begin recip_lattice
 1 0 0
 0 1 0
 0 0 1
end recip_lattice
begin kpoints
2
 0 0 0
 0.5 0 0
end kpoints
begin nnkpts
1
1 2 0 0 0
end nnkpts
";
    match read_nnkp(Cursor::new(wrong_count)) {
        Err(WannierError::Parse { file, kind, .. }) => {
            assert_eq!(file, "nnkp");
            assert_eq!(kind, ParseErrorKind::UnexpectedTokenCount);
        }
        other => panic!("expected count error, got {other:?}"),
    }
}
