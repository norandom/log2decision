//! Options for exploring, searching, refining
//! and reviewing discovery artifacts.

use super::{ArchiveArgs, Args, InputArgs, PathBuf, StateArg, ValueEnum};

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ExploreMethod {
    Npu,
    CharacterTrigram,
}
#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum ExploreScope {
    WithinPattern,
    AcrossPatterns,
    AllPatterns,
}
#[derive(Debug, Args)]
pub struct ExploreArgs {
    #[command(flatten)]
    pub artifact: ArtifactArgs,
    /// Zero-based row in saved refinement membership (see details)
    #[arg(long)]
    pub exemplar_row: usize,
    #[arg(long, value_enum)]
    pub method: ExploreMethod,
    #[arg(long, value_enum, default_value = "all-patterns")]
    pub scope: ExploreScope,
    #[arg(long, default_value_t = 20)]
    pub top_k: usize,
    #[arg(long, default_value_t = 0.2)]
    /// NPU cosine distance, or lexical 1-Jaccard; these scales are not calibrated alike
    pub radius: f64,
    /// Explicit outside-query scope: another source-bound saved refinement
    #[arg(long)]
    pub expand_artifact: Option<PathBuf>,
    /// Immutable 2.17 f0-s0-mask directory (two graphs/table/layout/exp-table)
    #[arg(long)]
    pub profile_dir: Option<PathBuf>,
    /// Require the exact profile from a previous report when replaying
    #[arg(long)]
    pub expect_profile: Option<String>,
    /// New immutable output bundle with report.json
    #[arg(long)]
    pub out: PathBuf,
}
#[derive(Debug, Args)]
pub struct SearchArgs {
    #[command(flatten)]
    pub input: InputArgs,
    #[command(flatten)]
    pub archive: ArchiveArgs,
    /// Existing project store, instead of --input
    #[arg(long, conflicts_with = "input")]
    pub store: Option<String>,
    #[arg(long, group = "query")]
    pub phrase: Option<String>,
    /// Whole-record content glob, distinct from --entry archive path filtering
    #[arg(long, group = "query")]
    pub glob: Option<String>,
    #[arg(long, group = "query")]
    pub regex: Option<String>,
    /// Store-only SQLite FTS5 trigram expression (intrinsically insensitive)
    #[arg(long, group = "query")]
    pub fts: Option<String>,
    #[arg(long)]
    pub insensitive: bool,
    #[arg(long, default_value = "selection")]
    pub name: String,
    #[arg(long, default_value_t = 10000)]
    pub max_members: u64,
    #[arg(long, default_value_t = 256)]
    pub max_patterns: usize,
    #[arg(long, default_value_t = 4096)]
    pub max_text_bytes: usize,
    /// New output directory; never replaces existing artifacts
    #[arg(long)]
    pub out: PathBuf,
}
#[derive(Debug, Args)]
pub struct ArtifactArgs {
    #[arg(long)]
    pub artifact: PathBuf,
}
#[derive(Debug, Args)]
pub struct DetailsArgs {
    #[command(flatten)]
    pub artifact: ArtifactArgs,
    #[arg(
        long,
        required_unless_present = "ungrouped",
        conflicts_with = "ungrouped"
    )]
    pub pattern: Option<usize>,
    #[arg(long)]
    pub ungrouped: bool,
}
#[derive(Debug, Args)]
pub struct SplitArgs {
    #[command(flatten)]
    pub artifact: ArtifactArgs,
    #[arg(long)]
    pub pattern: usize,
    #[arg(long)]
    pub regex: String,
    #[arg(long)]
    pub out: PathBuf,
}
#[derive(Debug, Args)]
pub struct MergeArgs {
    #[command(flatten)]
    pub artifact: ArtifactArgs,
    #[arg(long, value_delimiter = ',')]
    pub patterns: Vec<usize>,
    #[arg(long)]
    pub out: PathBuf,
}
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum PriorityArg {
    Normal,
    Promoted,
    Hidden,
}
#[derive(Debug, Args)]
pub struct PriorityArgs {
    #[command(flatten)]
    pub artifact: ArtifactArgs,
    #[arg(long)]
    pub pattern: usize,
    #[arg(long, value_enum)]
    pub priority: PriorityArg,
    #[arg(long)]
    pub out: PathBuf,
}
#[derive(Debug, Args)]
pub struct PreviewArgs {
    #[command(flatten)]
    pub artifact: ArtifactArgs,
    #[arg(long)]
    pub pattern: usize,
    /// If omitted, propose escaped literals with only observed/masked variable slots
    #[arg(long)]
    pub regex: Option<String>,
    /// Save the preview receipt; inspect it before discover save-query
    #[arg(long)]
    pub out: Option<PathBuf>,
}
#[derive(Debug, Args)]
pub struct SaveQueryArgs {
    #[command(flatten)]
    pub artifact: ArtifactArgs,
    #[arg(long)]
    pub preview: PathBuf,
    #[arg(long)]
    pub out: PathBuf,
}
#[derive(Debug, Args)]
pub struct ReviewArgs {
    #[command(flatten)]
    pub artifact: ArtifactArgs,
    #[arg(long)]
    pub selection: PathBuf,
    #[arg(long)]
    pub pattern: usize,
    #[arg(long, value_enum)]
    pub state: StateArg,
    #[arg(long)]
    pub analyst: String,
    #[arg(long)]
    pub action: String,
    /// Explicitly apply; otherwise only preview affected members
    #[arg(long, requires_all=["expect_revision", "out"])]
    pub apply: bool,
    /// Review revision printed by the preceding preview (pins target, label and action too)
    #[arg(long, requires = "apply")]
    pub expect_revision: Option<String>,
    #[arg(long, requires = "apply")]
    pub out: Option<PathBuf>,
}
#[derive(Clone, Copy, Debug, ValueEnum)]
pub enum ExportLabel {
    Good,
    Bad,
}
#[derive(Debug, Args)]
pub struct ExportArgs {
    #[command(flatten)]
    pub artifact: ArtifactArgs,
    #[arg(long)]
    pub selection: PathBuf,
    #[arg(long, value_enum)]
    pub label: ExportLabel,
    #[arg(long)]
    pub name: String,
    /// New bundle containing marks/<name>.json, selection.json and refinement.json
    #[arg(long)]
    pub out: PathBuf,
}
