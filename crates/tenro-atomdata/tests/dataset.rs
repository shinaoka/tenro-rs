use tenro_atomdata::dataset;

#[test]
fn reference_dataset_file_is_available() {
    let Some(path) = dataset::test_file("Si.pw-mt_fhi.UPF").expect("dataset lookup failed") else {
        return;
    };
    assert!(path.is_file());
    assert_eq!(
        path.file_name().and_then(|name| name.to_str()),
        Some("Si.pw-mt_fhi.UPF")
    );
}
