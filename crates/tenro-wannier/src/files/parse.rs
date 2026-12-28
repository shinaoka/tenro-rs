use std::iter::Enumerate;
use std::str::Lines;

use crate::{ParseErrorKind, Result, WannierError};

pub(crate) fn parse_error(file: &'static str, line: usize, kind: ParseErrorKind) -> WannierError {
    WannierError::Parse { file, line, kind }
}

pub(crate) fn read_text<R: std::io::Read>(mut reader: R) -> Result<String> {
    let mut text = String::new();
    reader.read_to_string(&mut text)?;
    Ok(text)
}

pub(crate) fn next_content_line<'a>(lines: &mut Enumerate<Lines<'a>>) -> Option<(usize, &'a str)> {
    for (index, line) in lines.by_ref() {
        if !line.trim().is_empty() {
            return Some((index + 1, line));
        }
    }
    None
}

pub(crate) fn tokens<'a>(
    file: &'static str,
    line: usize,
    text: &'a str,
    expected: usize,
) -> Result<Vec<&'a str>> {
    let fields: Vec<&str> = text.split_whitespace().collect();
    if fields.len() != expected {
        return Err(parse_error(
            file,
            line,
            ParseErrorKind::UnexpectedTokenCount,
        ));
    }
    Ok(fields)
}

pub(crate) fn parse_usize(file: &'static str, line: usize, token: &str) -> Result<usize> {
    token
        .parse()
        .map_err(|_| parse_error(file, line, ParseErrorKind::ExpectedInteger))
}

pub(crate) fn parse_i32(file: &'static str, line: usize, token: &str) -> Result<i32> {
    token
        .parse()
        .map_err(|_| parse_error(file, line, ParseErrorKind::ExpectedInteger))
}

pub(crate) fn parse_f64(file: &'static str, line: usize, token: &str) -> Result<f64> {
    let value: f64 = token
        .parse()
        .map_err(|_| parse_error(file, line, ParseErrorKind::ExpectedFloat))?;
    if !value.is_finite() {
        return Err(parse_error(file, line, ParseErrorKind::InvalidValue));
    }
    Ok(value)
}

pub(crate) fn parse_bool(file: &'static str, line: usize, token: &str) -> Result<bool> {
    match token.to_ascii_lowercase().as_str() {
        "t" | "true" | ".true." => Ok(true),
        "f" | "false" | ".false." => Ok(false),
        _ => Err(parse_error(file, line, ParseErrorKind::InvalidBool)),
    }
}

pub(crate) fn parse_f64_array<const N: usize>(
    file: &'static str,
    line: usize,
    fields: &[&str],
) -> Result<[f64; N]> {
    let mut values = [0.0_f64; N];
    for (index, field) in fields.iter().enumerate() {
        values[index] = parse_f64(file, line, field)?;
    }
    Ok(values)
}

pub(crate) fn parse_i32_array<const N: usize>(
    file: &'static str,
    line: usize,
    fields: &[&str],
) -> Result<[i32; N]> {
    let mut values = [0_i32; N];
    for (index, field) in fields.iter().enumerate() {
        values[index] = parse_i32(file, line, field)?;
    }
    Ok(values)
}
