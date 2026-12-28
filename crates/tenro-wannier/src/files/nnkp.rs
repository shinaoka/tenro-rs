use std::io::Read;
use std::iter::Enumerate;
use std::str::Lines;

use super::parse::{
    next_content_line, parse_bool, parse_error, parse_f64, parse_f64_array, parse_i32,
    parse_i32_array, parse_usize, read_text, tokens,
};
use crate::{ParseErrorKind, Result};

/// One projection entry of the `projections` block.
#[derive(Clone, Debug, PartialEq)]
pub struct Projection {
    /// Projection centre in fractional coordinates.
    pub centre: [f64; 3],
    /// Angular momentum `l`.
    pub l: i32,
    /// Magnetic index `m_r`.
    pub mr: i32,
    /// Radial function index `r`.
    pub radial: i32,
    /// Local z axis.
    pub z_axis: [f64; 3],
    /// Local x axis.
    pub x_axis: [f64; 3],
    /// Diffusivity `zona = Z/a` in reciprocal Angstrom.
    pub zona: f64,
}

/// One projection entry of the `spinor_projections` block.
#[derive(Clone, Debug, PartialEq)]
pub struct SpinorProjection {
    /// Spatial part of the projection.
    pub projection: Projection,
    /// Spin projection (`1` or `-1`).
    pub spin: i32,
    /// Spin quantisation axis.
    pub quant_axis: [f64; 3],
}

/// One line of the `nnkpts` block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NnkptLink {
    /// Zero-based k-point index.
    pub k: usize,
    /// Zero-based index of the periodic image of `k+b`.
    pub neighbor: usize,
    /// Reciprocal-lattice vector bringing `neighbor` to `k+b`.
    pub g: [i32; 3],
}

/// Contents of the `auto_projections` block.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutoProjections {
    /// Total number of target projections.
    pub num_projections: usize,
    /// Reserved flag (must be zero in the documented format).
    pub reserved_flag: i32,
}

/// Contents of a `.nnkp` file.
#[derive(Clone, Debug, PartialEq)]
pub struct Nnkp {
    /// First comment line of the file.
    pub comment: String,
    /// Value of the optional `calc_only_A` keyword.
    pub calc_only_a: bool,
    /// Direct lattice vectors in Angstrom.
    pub real_lattice: [[f64; 3]; 3],
    /// Reciprocal lattice vectors in inverse Angstrom.
    pub recip_lattice: [[f64; 3]; 3],
    /// k points in crystallographic coordinates of the reciprocal lattice.
    pub kpoints: Vec<[f64; 3]>,
    /// Entries of the `projections` block.
    pub projections: Vec<Projection>,
    /// Entries of the `spinor_projections` block.
    pub spinor_projections: Vec<SpinorProjection>,
    /// Number of nearest neighbours per k point.
    pub nntot: usize,
    /// Entries of the `nnkpts` block.
    pub links: Vec<NnkptLink>,
    /// Zero-based indices of the `exclude_bands` block.
    pub exclude_bands: Vec<usize>,
    /// Contents of the `auto_projections` block when present.
    pub auto_projections: Option<AutoProjections>,
}

type LineIter<'a> = Enumerate<Lines<'a>>;

fn collect_block<'a>(
    lines: &mut LineIter<'a>,
    file: &'static str,
    name: &str,
    begin_line: usize,
) -> Result<Vec<(usize, &'a str)>> {
    let mut body = Vec::new();
    while let Some((line, text)) = next_content_line(lines) {
        let trimmed = text.trim();
        let mut fields = trimmed.split_whitespace();
        if fields.next() == Some("end") && fields.next() == Some(name) && fields.next().is_none() {
            return Ok(body);
        }
        body.push((line, text));
    }
    Err(parse_error(
        file,
        begin_line,
        ParseErrorKind::IncompleteBlock,
    ))
}

fn parse_lattice(
    file: &'static str,
    body: &[(usize, &str)],
    block_line: usize,
) -> Result<[[f64; 3]; 3]> {
    if body.len() != 3 {
        return Err(parse_error(
            file,
            block_line,
            ParseErrorKind::UnexpectedTokenCount,
        ));
    }
    let mut lattice = [[0.0_f64; 3]; 3];
    for (row, (line, text)) in body.iter().enumerate() {
        let fields = tokens(file, *line, text, 3)?;
        lattice[row] = parse_f64_array::<3>(file, *line, &fields)?;
    }
    Ok(lattice)
}

fn parse_kpoints(
    file: &'static str,
    body: &[(usize, &str)],
    block_line: usize,
) -> Result<Vec<[f64; 3]>> {
    let (first_line, first_text) = body
        .first()
        .ok_or_else(|| parse_error(file, block_line, ParseErrorKind::UnexpectedEof))?;
    let fields = tokens(file, *first_line, first_text, 1)?;
    let num_kpts = parse_usize(file, *first_line, fields[0])?;
    let expected_len = num_kpts
        .checked_add(1)
        .ok_or_else(|| parse_error(file, *first_line, ParseErrorKind::InvalidValue))?;
    if num_kpts == 0 || body.len() != expected_len {
        return Err(parse_error(
            file,
            *first_line,
            ParseErrorKind::UnexpectedTokenCount,
        ));
    }
    let mut kpoints = Vec::with_capacity(num_kpts);
    for (line, text) in &body[1..] {
        let fields = tokens(file, *line, text, 3)?;
        kpoints.push(parse_f64_array::<3>(file, *line, &fields)?);
    }
    Ok(kpoints)
}

fn parse_projections(
    file: &'static str,
    body: &[(usize, &str)],
    block_line: usize,
    spinor: bool,
) -> Result<(Vec<Projection>, Vec<SpinorProjection>)> {
    let (first_line, first_text) = body
        .first()
        .ok_or_else(|| parse_error(file, block_line, ParseErrorKind::UnexpectedEof))?;
    let fields = tokens(file, *first_line, first_text, 1)?;
    let count = parse_usize(file, *first_line, fields[0])?;
    let lines_per_projection = if spinor { 3 } else { 2 };
    let expected_len = count
        .checked_mul(lines_per_projection)
        .and_then(|lines| lines.checked_add(1))
        .ok_or_else(|| parse_error(file, *first_line, ParseErrorKind::InvalidValue))?;
    if body.len() != expected_len {
        return Err(parse_error(
            file,
            *first_line,
            ParseErrorKind::UnexpectedTokenCount,
        ));
    }
    let mut projections = Vec::with_capacity(count);
    let mut spinor_projections = Vec::with_capacity(if spinor { count } else { 0 });
    for index in 0..count {
        let base = 1 + index * lines_per_projection;
        let (line1, text1) = body[base];
        let fields1 = tokens(file, line1, text1, 6)?;
        let centre = parse_f64_array::<3>(file, line1, &fields1[0..3])?;
        let l = parse_i32(file, line1, fields1[3])?;
        let mr = parse_i32(file, line1, fields1[4])?;
        let radial = parse_i32(file, line1, fields1[5])?;
        let (line2, text2) = body[base + 1];
        let fields2 = tokens(file, line2, text2, 7)?;
        let z_axis = parse_f64_array::<3>(file, line2, &fields2[0..3])?;
        let x_axis = parse_f64_array::<3>(file, line2, &fields2[3..6])?;
        let zona = parse_f64(file, line2, fields2[6])?;
        let projection = Projection {
            centre,
            l,
            mr,
            radial,
            z_axis,
            x_axis,
            zona,
        };
        if spinor {
            let (line3, text3) = body[base + 2];
            let fields3 = tokens(file, line3, text3, 4)?;
            let spin = parse_i32(file, line3, fields3[0])?;
            let quant_axis = parse_f64_array::<3>(file, line3, &fields3[1..4])?;
            spinor_projections.push(SpinorProjection {
                projection,
                spin,
                quant_axis,
            });
        } else {
            projections.push(projection);
        }
    }
    Ok((projections, spinor_projections))
}

struct ParsedNnkpts {
    nntot: usize,
    links: Vec<(usize, NnkptLink)>,
    first_line: usize,
}

fn parse_nnkpts(
    file: &'static str,
    body: &[(usize, &str)],
    block_line: usize,
) -> Result<ParsedNnkpts> {
    let (first_line, first_text) = body
        .first()
        .ok_or_else(|| parse_error(file, block_line, ParseErrorKind::UnexpectedEof))?;
    let fields = tokens(file, *first_line, first_text, 1)?;
    let nntot = parse_usize(file, *first_line, fields[0])?;
    let mut links = Vec::with_capacity(body.len().saturating_sub(1));
    for (line, text) in &body[1..] {
        let fields = tokens(file, *line, text, 5)?;
        let k = parse_usize(file, *line, fields[0])?;
        let neighbor = parse_usize(file, *line, fields[1])?;
        if k == 0 || neighbor == 0 {
            return Err(parse_error(file, *line, ParseErrorKind::InvalidIndex));
        }
        let g = parse_i32_array::<3>(file, *line, &fields[2..5])?;
        links.push((
            *line,
            NnkptLink {
                k: k - 1,
                neighbor: neighbor - 1,
                g,
            },
        ));
    }
    Ok(ParsedNnkpts {
        nntot,
        links,
        first_line: *first_line,
    })
}

fn parse_exclude_bands(
    file: &'static str,
    body: &[(usize, &str)],
    block_line: usize,
) -> Result<Vec<usize>> {
    let (first_line, first_text) = body
        .first()
        .ok_or_else(|| parse_error(file, block_line, ParseErrorKind::UnexpectedEof))?;
    let fields = tokens(file, *first_line, first_text, 1)?;
    let count = parse_usize(file, *first_line, fields[0])?;
    let mut bands = Vec::new();
    for (line, text) in &body[1..] {
        for field in text.split_whitespace() {
            let band = parse_usize(file, *line, field)?;
            if band == 0 {
                return Err(parse_error(file, *line, ParseErrorKind::InvalidIndex));
            }
            bands.push(band - 1);
        }
    }
    if bands.len() != count {
        return Err(parse_error(
            file,
            *first_line,
            ParseErrorKind::UnexpectedTokenCount,
        ));
    }
    Ok(bands)
}

fn parse_auto_projections(
    file: &'static str,
    body: &[(usize, &str)],
    block_line: usize,
) -> Result<AutoProjections> {
    let (first_line, _) = body
        .first()
        .ok_or_else(|| parse_error(file, block_line, ParseErrorKind::UnexpectedEof))?;
    let mut fields: Vec<(&str, usize)> = Vec::new();
    for (line, text) in body {
        for field in text.split_whitespace() {
            fields.push((field, *line));
        }
    }
    if fields.len() != 2 {
        return Err(parse_error(
            file,
            *first_line,
            ParseErrorKind::UnexpectedTokenCount,
        ));
    }
    let num_projections = parse_usize(file, fields[0].1, fields[0].0)?;
    let reserved_flag = parse_i32(file, fields[1].1, fields[1].0)?;
    Ok(AutoProjections {
        num_projections,
        reserved_flag,
    })
}

/// Reads a `.nnkp` file.
///
/// # Errors
///
/// Returns a typed parse error with the line number for malformed input,
/// missing blocks, or inconsistent `nnkpts` counts.
pub fn read_nnkp<R: Read>(reader: R) -> Result<Nnkp> {
    let text = read_text(reader)?;
    let mut lines = text.lines().enumerate();
    let comment = lines
        .next()
        .map(|(_, line)| line.trim_end_matches('\r').to_string())
        .unwrap_or_default();

    let mut calc_only_a = false;
    let mut calc_seen = false;
    let mut real_lattice: Option<[[f64; 3]; 3]> = None;
    let mut recip_lattice: Option<[[f64; 3]; 3]> = None;
    let mut kpoints: Option<Vec<[f64; 3]>> = None;
    let mut projections: Option<Vec<Projection>> = None;
    let mut spinor_projections: Option<Vec<SpinorProjection>> = None;
    let mut nnkpts: Option<ParsedNnkpts> = None;
    let mut exclude_bands: Option<Vec<usize>> = None;
    let mut auto_projections: Option<AutoProjections> = None;

    while let Some((line, line_text)) = next_content_line(&mut lines) {
        let trimmed = line_text.trim();
        if trimmed.starts_with('#') || trimmed.starts_with('!') {
            continue;
        }
        let fields: Vec<&str> = trimmed.split_whitespace().collect();
        if fields.first() == Some(&"begin") {
            if fields.len() != 2 {
                return Err(parse_error(
                    "nnkp",
                    line,
                    ParseErrorKind::UnexpectedTokenCount,
                ));
            }
            let name = fields[1];
            let body = collect_block(&mut lines, "nnkp", name, line)?;
            match name {
                "real_lattice" => {
                    if real_lattice.is_some() {
                        return Err(parse_error(
                            "nnkp",
                            line,
                            ParseErrorKind::DuplicateBlock("real_lattice"),
                        ));
                    }
                    real_lattice = Some(parse_lattice("nnkp", &body, line)?);
                }
                "recip_lattice" => {
                    if recip_lattice.is_some() {
                        return Err(parse_error(
                            "nnkp",
                            line,
                            ParseErrorKind::DuplicateBlock("recip_lattice"),
                        ));
                    }
                    recip_lattice = Some(parse_lattice("nnkp", &body, line)?);
                }
                "kpoints" => {
                    if kpoints.is_some() {
                        return Err(parse_error(
                            "nnkp",
                            line,
                            ParseErrorKind::DuplicateBlock("kpoints"),
                        ));
                    }
                    kpoints = Some(parse_kpoints("nnkp", &body, line)?);
                }
                "projections" => {
                    if projections.is_some() {
                        return Err(parse_error(
                            "nnkp",
                            line,
                            ParseErrorKind::DuplicateBlock("projections"),
                        ));
                    }
                    let (parsed, _) = parse_projections("nnkp", &body, line, false)?;
                    projections = Some(parsed);
                }
                "spinor_projections" => {
                    if spinor_projections.is_some() {
                        return Err(parse_error(
                            "nnkp",
                            line,
                            ParseErrorKind::DuplicateBlock("spinor_projections"),
                        ));
                    }
                    let (_, parsed) = parse_projections("nnkp", &body, line, true)?;
                    spinor_projections = Some(parsed);
                }
                "nnkpts" => {
                    if nnkpts.is_some() {
                        return Err(parse_error(
                            "nnkp",
                            line,
                            ParseErrorKind::DuplicateBlock("nnkpts"),
                        ));
                    }
                    nnkpts = Some(parse_nnkpts("nnkp", &body, line)?);
                }
                "exclude_bands" => {
                    if exclude_bands.is_some() {
                        return Err(parse_error(
                            "nnkp",
                            line,
                            ParseErrorKind::DuplicateBlock("exclude_bands"),
                        ));
                    }
                    exclude_bands = Some(parse_exclude_bands("nnkp", &body, line)?);
                }
                "auto_projections" => {
                    if auto_projections.is_some() {
                        return Err(parse_error(
                            "nnkp",
                            line,
                            ParseErrorKind::DuplicateBlock("auto_projections"),
                        ));
                    }
                    auto_projections = Some(parse_auto_projections("nnkp", &body, line)?);
                }
                _ => {
                    return Err(parse_error("nnkp", line, ParseErrorKind::UnexpectedBlock));
                }
            }
        } else if fields
            .first()
            .is_some_and(|field| field.trim_end_matches(':') == "calc_only_A")
        {
            if calc_seen {
                return Err(parse_error("nnkp", line, ParseErrorKind::DuplicateEntry));
            }
            let mut value_fields = fields[1..].iter().copied().filter(|field| *field != ":");
            let value = value_fields
                .next()
                .ok_or_else(|| parse_error("nnkp", line, ParseErrorKind::InvalidBool))?;
            if value_fields.next().is_some() {
                return Err(parse_error(
                    "nnkp",
                    line,
                    ParseErrorKind::UnexpectedTokenCount,
                ));
            }
            calc_only_a = parse_bool("nnkp", line, value)?;
            calc_seen = true;
        } else {
            return Err(parse_error("nnkp", line, ParseErrorKind::UnexpectedBlock));
        }
    }

    let real_lattice = real_lattice
        .ok_or_else(|| parse_error("nnkp", 1, ParseErrorKind::MissingBlock("real_lattice")))?;
    let recip_lattice = recip_lattice
        .ok_or_else(|| parse_error("nnkp", 1, ParseErrorKind::MissingBlock("recip_lattice")))?;
    let kpoints =
        kpoints.ok_or_else(|| parse_error("nnkp", 1, ParseErrorKind::MissingBlock("kpoints")))?;
    let num_kpts = kpoints.len();
    let (nntot, links) = if let Some(parsed) = nnkpts {
        let expected = parsed
            .nntot
            .checked_mul(num_kpts)
            .ok_or_else(|| parse_error("nnkp", parsed.first_line, ParseErrorKind::InvalidValue))?;
        if parsed.links.len() != expected {
            return Err(parse_error(
                "nnkp",
                parsed.first_line,
                ParseErrorKind::UnexpectedTokenCount,
            ));
        }
        let mut counts = vec![0usize; num_kpts];
        let mut links = Vec::with_capacity(parsed.links.len());
        for (line, link) in parsed.links {
            if link.k >= num_kpts || link.neighbor >= num_kpts {
                return Err(parse_error("nnkp", line, ParseErrorKind::InvalidIndex));
            }
            counts[link.k] += 1;
            links.push(link);
        }
        if counts.iter().any(|&count| count != parsed.nntot) {
            return Err(parse_error(
                "nnkp",
                parsed.first_line,
                ParseErrorKind::InvalidValue,
            ));
        }
        (parsed.nntot, links)
    } else {
        if !calc_only_a {
            return Err(parse_error(
                "nnkp",
                1,
                ParseErrorKind::MissingBlock("nnkpts"),
            ));
        }
        (0, Vec::new())
    };

    Ok(Nnkp {
        comment,
        calc_only_a,
        real_lattice,
        recip_lattice,
        kpoints,
        projections: projections.unwrap_or_default(),
        spinor_projections: spinor_projections.unwrap_or_default(),
        nntot,
        links,
        exclude_bands: exclude_bands.unwrap_or_default(),
        auto_projections,
    })
}

#[cfg(test)]
mod tests;
