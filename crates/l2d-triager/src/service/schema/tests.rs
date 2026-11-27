use super::*;

#[test]
fn every_served_tool_is_listed_with_closed_arguments() {
    let tools = tools();
    let listed: Vec<&str> = tools
        .as_array()
        .unwrap()
        .iter()
        .map(|tool| tool["name"].as_str().unwrap())
        .collect();
    assert_eq!(listed, crate::service::TOOLS);
    for tool in tools.as_array().unwrap() {
        let input = &tool["inputSchema"];
        assert_eq!(input["additionalProperties"], false, "{tool}");
        let properties = input["properties"].as_object().unwrap();
        // The project and the disclosure profile belong to the host.
        for name in ["project", "profile", "disclosure"] {
            assert!(!properties.contains_key(name), "{tool}");
        }
    }
}
