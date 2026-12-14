//! Reads the provider placement report and the first execution profile.
//! Checks that the graph runs on the NPU with the permitted CPU boundary nodes.

use l2d_core::{Placement, PlacementSource};

// ---------------------------------------------------------------------------------------
// The placement report
// ---------------------------------------------------------------------------------------

/// A node the provider left to the CPU, as its report names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReportNode {
    pub operator: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
}

/// What the provider's report (`vitisai_ep_report.json`) says about where the nodes of a
/// model run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementReport {
    pub npu_nodes: u32,
    pub cpu_nodes: u32,
    pub all_nodes: u32,
    /// The nodes left to the CPU, in the report's order.
    pub cpu: Vec<ReportNode>,
    /// How many subgraphs the provider compiled for the NPU, when the report says.
    pub subgraphs: Option<usize>,
}

impl PlacementReport {
    /// Reads a report. Every entry of its `nodeStat` list must be on `NPU` or on `CPU`;
    /// anything else is an error that says what was found.
    pub fn parse(report: &str) -> Result<Self, String> {
        let json: serde_json::Value =
            serde_json::from_str(report).map_err(|error| format!("report is not JSON: {error}"))?;
        let nodes = json
            .get("nodeStat")
            .and_then(|value| value.as_array())
            .ok_or("report has no `nodeStat` list")?;
        let mut placement = PlacementReport {
            npu_nodes: 0,
            cpu_nodes: 0,
            all_nodes: u32::try_from(nodes.len()).map_err(|_| "report lists too many nodes")?,
            cpu: Vec::new(),
            subgraphs: json
                .get("subgraphStat")
                .and_then(|value| value.as_array())
                .map(Vec::len),
        };
        let names = |node: &serde_json::Value, key: &str| -> Vec<String> {
            node.get(key)
                .and_then(|value| value.as_array())
                .map(|names| {
                    names
                        .iter()
                        .filter_map(|name| name.as_str())
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default()
        };
        for (index, node) in nodes.iter().enumerate() {
            match node.get("device").and_then(|device| device.as_str()) {
                Some("NPU") => placement.npu_nodes += 1,
                Some("CPU") => {
                    placement.cpu_nodes += 1;
                    placement.cpu.push(ReportNode {
                        operator: node
                            .get("opType")
                            .and_then(|op| op.as_str())
                            .unwrap_or("?")
                            .to_string(),
                        inputs: names(node, "input"),
                        outputs: names(node, "output"),
                    });
                }
                other => return Err(format!("node {index} of `nodeStat` is on {other:?}")),
            }
        }
        Ok(placement)
    }

    /// The operators of the nodes left to the CPU, in the report's order.
    pub fn cpu_operators(&self) -> Vec<&str> {
        self.cpu.iter().map(|node| node.operator.as_str()).collect()
    }

    /// Whether the model runs on the NPU: the report covers the `nodes` nodes of the
    /// model that was handed to the provider, at least one node is on the NPU, and a
    /// node on the CPU is either the `QuantizeLinear` that reads the model input `input`
    /// or the `DequantizeLinear` that produces the model output `output`. Those two turn
    /// the float input into bytes and the output bytes into floats at the two ends of
    /// the graph; the provider leaves them to the CPU (33 of 35 nodes on the NPU for
    /// architecture v1). Anything else on the CPU is refused, with the reason.
    pub fn npu_only(&self, nodes: usize, input: &str, output: &str) -> Result<(), String> {
        if self.all_nodes as usize != nodes {
            return Err(format!(
                "the placement report lists {} nodes, the model handed to the provider has \
                 {nodes}: the report is not this model's",
                self.all_nodes
            ));
        }
        if self.npu_nodes == 0 {
            return Err(format!(
                "no node of the model is on the NPU: all {} are on the CPU (the provider did \
                 not compile the model)",
                self.cpu_nodes
            ));
        }
        let at_the_input = |node: &ReportNode| {
            node.operator == "QuantizeLinear" && node.inputs.first().is_some_and(|x| x == input)
        };
        let at_the_output = |node: &ReportNode| {
            node.operator == "DequantizeLinear" && node.outputs.iter().any(|y| y == output)
        };
        let elsewhere: Vec<String> = self
            .cpu
            .iter()
            .filter(|node| !at_the_input(node) && !at_the_output(node))
            .map(|node| {
                format!(
                    "{} (output `{}`)",
                    node.operator,
                    node.outputs.first().map_or("?", String::as_str)
                )
            })
            .collect();
        if !elsewhere.is_empty() {
            let listed: Vec<&str> = elsewhere.iter().take(5).map(String::as_str).collect();
            return Err(format!(
                "{} of {} nodes are on the CPU, and {} of them are not the quantize nodes at \
                 the model's input `{input}` and output `{output}`: {}{}",
                self.cpu_nodes,
                self.all_nodes,
                elsewhere.len(),
                listed.join(", "),
                if elsewhere.len() > listed.len() {
                    ", ..."
                } else {
                    ""
                }
            ));
        }
        Ok(())
    }

    /// The node counts in the run record's form.
    pub fn placement(&self) -> Placement {
        Placement {
            npu_nodes: self.npu_nodes,
            cpu_nodes: self.cpu_nodes,
            source: PlacementSource::ProviderReport,
        }
    }
}

/// The name ONNX Runtime gives the Vitis AI provider.
pub const VITIS_PROVIDER: &str = "VitisAIExecutionProvider";

/// The name ONNX Runtime gives its CPU provider. The session never registers it; ONNX
/// Runtime has it in every session, and a profile may attribute the quantize nodes at
/// the two ends of the graph to it.
pub const CPU_PROVIDER: &str = "CPUExecutionProvider";

/// How the Vitis AI provider names, in a profile, the node it made of a part of the
/// graph it compiled: this prefix and a number.
pub const COMPILED_PART_PREFIX: &str = "vitis_ai_ep_";

/// Which provider executed the nodes of one run, from ONNX Runtime's own profile of that
/// run. This is evidence of the session that is open, where the placement report is the
/// plan of the compilation that filled the cache folder, possibly an earlier one: with a
/// damaged `context.json` beside an intact report the provider opened a session that
/// ran every node on the CPU, without an error (found on the reference host, task 2.6).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ExecutedNodes {
    /// The operators of the nodes executed through the Vitis AI provider, in the order
    /// of the run. The provider runs the part of the graph it compiled as one node.
    pub on_provider: Vec<String>,
    /// Nodes executed through another provider: operator and provider, in the order of
    /// the run.
    pub elsewhere: Vec<(String, String)>,
}

impl ExecutedNodes {
    /// Reads a profile: a JSON list of events, of which an event of the category `Node`
    /// whose name ends in `_kernel_time` is one execution of one node, with the provider
    /// and the operator in its `args`.
    pub fn parse(profile: &str) -> Result<Self, String> {
        let json: serde_json::Value = serde_json::from_str(profile)
            .map_err(|error| format!("profile is not JSON: {error}"))?;
        let events = json.as_array().ok_or("profile is not a list of events")?;
        let mut executed = ExecutedNodes::default();
        for event in events {
            let text = |key: &str| event.get(key).and_then(|value| value.as_str());
            let name = text("name").unwrap_or("");
            if text("cat") != Some("Node") || !name.ends_with("_kernel_time") {
                continue;
            }
            let arg = |key: &str| {
                event
                    .get("args")
                    .and_then(|args| args.get(key))
                    .and_then(|value| value.as_str())
            };
            let provider =
                arg("provider").ok_or(format!("node event `{name}` names no provider"))?;
            let operator = arg("op_name").unwrap_or("?").to_string();
            if provider == VITIS_PROVIDER {
                executed.on_provider.push(operator);
            } else {
                executed.elsewhere.push((operator, provider.to_string()));
            }
        }
        Ok(executed)
    }

    /// Whether the run was a run on the NPU. Only this is accepted:
    ///
    /// - through the Vitis AI provider: nodes the provider made of the parts of the
    ///   graph it compiled (named [`COMPILED_PART_PREFIX`]`<n>`), at least one of them,
    ///   and the quantize nodes at the two ends of the graph (`QuantizeLinear`,
    ///   `DequantizeLinear`);
    /// - through [`CPU_PROVIDER`]: at most one `QuantizeLinear` and at most one
    ///   `DequantizeLinear`.
    ///
    /// Every other node is refused and named in the reason: any other operator through
    /// the Vitis AI provider, any other or further node on the CPU provider, and any
    /// node on a provider that is neither of the two.
    ///
    /// On the reference host a session on the NPU shows three nodes through the
    /// provider (`QuantizeLinear`, `vitis_ai_ep_<n>`, `DequantizeLinear`) and none
    /// elsewhere; the session that fell back shows the two quantize nodes through the
    /// provider and nine nodes on the CPU provider (`Transpose`, `QLinearConv`, ...).
    pub fn npu_only(&self) -> Result<(), String> {
        let mut refused: Vec<String> = Vec::new();
        // The quantize nodes at the ends run through the provider also in a session
        // that fell back to the CPU, so they are accepted but are no evidence.
        let mut compiled = 0usize;
        for operator in &self.on_provider {
            if operator.starts_with(COMPILED_PART_PREFIX) {
                compiled += 1;
            } else if operator != "QuantizeLinear" && operator != "DequantizeLinear" {
                refused.push(format!("{operator} ({VITIS_PROVIDER})"));
            }
        }
        let (mut quantize, mut dequantize) = (0usize, 0usize);
        for (operator, provider) in &self.elsewhere {
            let seen = match operator.as_str() {
                "QuantizeLinear" if provider == CPU_PROVIDER => &mut quantize,
                "DequantizeLinear" if provider == CPU_PROVIDER => &mut dequantize,
                _ => {
                    refused.push(format!("{operator} ({provider})"));
                    continue;
                }
            };
            *seen += 1;
            if *seen > 1 {
                refused.push(format!("{operator} ({provider})"));
            }
        }
        if compiled > 0 && refused.is_empty() {
            return Ok(());
        }
        let listed = if refused.is_empty() {
            "no node of a compiled part was executed".to_string()
        } else {
            format!(
                "not accepted: {}{}",
                refused[..refused.len().min(6)].join(", "),
                if refused.len() > 6 { ", ..." } else { "" }
            )
        };
        Err(format!(
            "in a run of the open session ONNX Runtime executed {} node(s) through \
             {VITIS_PROVIDER}, {compiled} of them compiled parts \
             (`{COMPILED_PART_PREFIX}<n>`), and {} through other providers; {listed}",
            self.on_provider.len(),
            self.elsewhere.len(),
        ))
    }
}
