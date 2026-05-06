import akshare as ak, time, json
# 测试申万行业接口
try:
    df = ak.stock_board_industry_name_em()
    print("stock_board_industry_name_em OK", len(df))
    print(df.head(2).to_dict('records'))
except Exception as e:
    print("Error:", type(e).__name__, str(e)[:200])
