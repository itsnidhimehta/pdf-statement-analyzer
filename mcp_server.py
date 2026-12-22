import os
import json

from mcp.server.mcpserver import MCPServer

from extractor import extract_transactions
from analyzer import(
    clean_transactions,
    overall_summary,
    spend_by_category,
    find_balance_mismatches,
)

mcp = MCPServer("finance-analyzer")

def load_statement(file_path: str):
    """Read a statement file and return a clean transactions table."""
    file_name = os.path.basename(file_path)
    with open(file_path,"rb") as f:
        raw, method = extract_transactions(f,file_name)
    return clean_transactions(raw)

@mcp.tool()
def statement_summary(file_path:str) ->dict:
    """Give the overall summary of bank statement: totals of money in, money out and balance.
    file_path is the full path of the statement file(PDF, Excel, CSV or Word)."""
    df = load_statement(file_path)
    summary = overall_summary(df)
    return json.loads(json.dumps(summary, default=str))

@mcp.tool()
def category_spend(file_path:str) -> dict:
    """Show how much was spent in each category (Food, health, shopping, etc.
    for a bank statement. file_path is the full path of the statement file."""
    df = load_statement(file_path)
    return json.loads(spend_by_category(df).to_json())

@mcp.tool()
def balance_mismatches(file_path:str) -> list:
    """Find rows where the running balance does not add up, which can mean a missing
    or wrongly read transaction. file_path is the full path of the statement file."""
    df = load_statement(file_path)
    result=find_balance_mismatches(df)
    return json.loads(result.to_json(orient="records", date_format="iso"))

if __name__ == "__main__":
    mcp.run(transport="stdio")