//! Fixed checkpoint metadata shared by the converter and the download helper.
use crate::config::{Family, ModelConfig};
use anyhow::Result;
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum Base {
    Bs62,
    Xe,
    Mel60,
    Large,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Preset {
    pub url: String,
    pub sha256: String,
    pub license: String,
    base: Base,
    stems: Vec<String>,
    chunk_samples: usize,
    overlap: usize,
    dim: Option<usize>,
    depth: Option<usize>,
    hop: Option<usize>,
    mask_expansion: Option<usize>,
}

impl Preset {
    pub fn config(&self) -> Result<ModelConfig> {
        let base = match self.base {
            Base::Bs62 => ModelConfig::bs_62(false),
            Base::Xe => ModelConfig::leap_xe(false),
            Base::Mel60 => ModelConfig::mel_karaoke(),
            Base::Large => ModelConfig {
                family: Family::BsRoformerLarge,
                zero_dc: false,
                ..ModelConfig::bs_62(true)
            },
        };
        let c = ModelConfig {
            dim: self.dim.unwrap_or(base.dim),
            depth: self.depth.unwrap_or(base.depth),
            hop: self.hop.unwrap_or(base.hop),
            mask_expansion: self.mask_expansion.unwrap_or(base.mask_expansion),
            stems: self.stems.clone(),
            chunk_samples: self.chunk_samples,
            overlap: self.overlap,
            ..base
        };
        c.validate()?;
        Ok(c)
    }
}

pub fn extended() -> Result<BTreeMap<String, Preset>> {
    Ok(serde_json::from_str(include_str!(
        "../../../configs/extended-presets.json"
    ))?)
}
