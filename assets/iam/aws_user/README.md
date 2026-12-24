# IAM

Policy for the AWS user whose credentials are exchanged for temporary credentials used by the project.

Least privilege for only the APIs and models the project uses:

- Invokes four Bedrock foundation models: Nova 2 Lite, Nova Pro, Nova Micro, and Titan Embed Text V2.
- Calls the AgentCore Web Search API (`bedrock-agentcore:InvokeWebSearch` on the AWS managed `web-search.v1` tool).
