use tenro_atomdata::reference::{
    Array, Complex64, FORMAT_VERSION, ReferenceError, ReferenceFile, parse,
};

const SAMPLE: &str = "\
tenro-reference 1
record scf-step
meta program SIRIUS
meta dataset.si-nc-lda abc123
int num_atoms 1
float total -3.5e+00
array density_input c128 2 1 2
1.0 0.0 2.0 -0.5
array atom_matrix_offset i64 1 2
0 4
array d_complete f64 2 2 2
1.0 2.0
3.0 4.0
end
";

#[test]
fn parses_header_metadata_scalars_and_arrays() {
    let file = parse(SAMPLE).expect("sample parses");
    assert_eq!(file.version, FORMAT_VERSION);
    assert_eq!(file.records.len(), 1);
    let record = file.record("scf-step").expect("record");
    assert_eq!(record.meta("program").unwrap(), "SIRIUS");
    assert_eq!(record.meta("dataset.si-nc-lda").unwrap(), "abc123");
    assert_eq!(record.integer("num_atoms").unwrap(), 1);
    assert_eq!(record.scalar("total").unwrap(), -3.5);

    let (dims, density) = record.c128_array("density_input").unwrap();
    assert_eq!(dims, &[1, 2]);
    assert_eq!(
        density,
        &[
            Complex64 { re: 1.0, im: 0.0 },
            Complex64 { re: 2.0, im: -0.5 }
        ]
    );

    let (dims, offsets) = record.i64_array("atom_matrix_offset").unwrap();
    assert_eq!(dims, &[2]);
    assert_eq!(offsets, &[0, 4]);

    let (dims, matrix) = record.f64_array("d_complete").unwrap();
    assert_eq!(dims, &[2, 2]);
    assert_eq!(matrix, &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(
        record.expect_f64_shape("d_complete", &[2, 2]).unwrap(),
        &[1.0, 2.0, 3.0, 4.0]
    );
}

#[test]
fn missing_field_is_typed() {
    let file = parse(SAMPLE).unwrap();
    let record = file.record("scf-step").unwrap();
    assert_eq!(
        record.scalar("absent").unwrap_err(),
        ReferenceError::MissingField {
            record: "scf-step".to_owned(),
            field: "absent".to_owned(),
        }
    );
}

#[test]
fn wrong_type_and_shape_are_typed() {
    let file = parse(SAMPLE).unwrap();
    let record = file.record("scf-step").unwrap();
    assert!(matches!(
        record.f64_array("density_input").unwrap_err(),
        ReferenceError::WrongType { .. }
    ));
    assert!(matches!(
        record.expect_f64_shape("d_complete", &[4]).unwrap_err(),
        ReferenceError::ShapeMismatch { .. }
    ));
    assert!(matches!(
        record.expect_rank("d_complete", 3).unwrap_err(),
        ReferenceError::RankMismatch { .. }
    ));
}

#[test]
fn malformed_inputs_are_typed() {
    assert_eq!(parse("").unwrap_err(), ReferenceError::MissingHeader);
    assert_eq!(
        parse("tenro-reference 2\n").unwrap_err(),
        ReferenceError::UnsupportedVersion(2)
    );
    assert!(matches!(
        parse("tenro-reference 1\nrecord a\nmeta x 1\nmeta x 2\nend\n").unwrap_err(),
        ReferenceError::DuplicateField { .. }
    ));
    assert_eq!(
        parse("tenro-reference 1\nrecord a\nint x 1\n").unwrap_err(),
        ReferenceError::UnclosedRecord
    );
    assert!(matches!(
        parse("tenro-reference 1\nrecord a\narray x f64 1 2\n1.0\nend\n").unwrap_err(),
        ReferenceError::Syntax { .. }
    ));
    assert!(matches!(
        parse("tenro-reference 1\nrecord a\narray x f64 1 2\n1.0 2.0 3.0\nend\n").unwrap_err(),
        ReferenceError::Syntax { .. }
    ));
    assert!(matches!(
        parse("tenro-reference 1\nrecord a\narray x f64 1 2\n1.0 nope\nend\n").unwrap_err(),
        ReferenceError::Syntax { .. }
    ));
    assert!(matches!(
        parse("tenro-reference 1\nrecord a\nint x 1\nfloat x 2.0\nend\n").unwrap_err(),
        ReferenceError::DuplicateField { .. }
    ));
    assert!(matches!(
        parse("tenro-reference 1\nrecord a\narray x f64 18446744073709551615\nend\n").unwrap_err(),
        ReferenceError::Syntax { .. }
    ));
}

#[test]
fn multiple_records_and_array_kinds() {
    let text = "\
tenro-reference 1
record first
array values i64 2 1 2
1 2
end
record second
array z c128 1 1
3.0 4.0
end
";
    let file = parse(text).unwrap();
    assert_eq!(file.records.len(), 2);
    assert_eq!(file.records[0].kind, "first");
    assert_eq!(
        file.records[0].arrays.get("values"),
        Some(&Array::I64 {
            dims: vec![1, 2],
            data: vec![1, 2]
        })
    );
    assert_eq!(
        file.records[1].arrays.get("z"),
        Some(&Array::C128 {
            dims: vec![1],
            data: vec![Complex64 { re: 3.0, im: 4.0 }]
        })
    );
}

#[test]
fn read_file_reports_io_error() {
    let error = ReferenceFile::read_file("/definitely/not/a/reference/file").unwrap_err();
    assert!(matches!(error, ReferenceError::Io(_)));
}
