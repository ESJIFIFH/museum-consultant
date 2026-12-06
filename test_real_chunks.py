from mcp_client import MCPTools

tools = MCPTools(
    server_script="mcp_proxy_server.py",
    timeout=240,
)

try:
    result = tools.call(
        "search",
        query="Портрет юноши в золотом венке",
        k=3,
    )

    print("Количество результатов:", len(result))

    for i, chunk in enumerate(result, 1):
        print(f"\n=== ФРАГМЕНТ {i} ===")
        print("Поля:", list(chunk.keys()))
        for key, value in chunk.items():
            print(f"{key}: {value}")

finally:
    tools.close()