from fastapi import FastAPI, HTTPException, Depends, Header
from pydantic import BaseModel
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import json
import akshare as ak
import os
 
app = FastAPI()

@app.get("/")
async def root():
    return {"message": "Stock Analysis API is running", "status": "ok"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}
 
# 参数配置
params = {
    'ma_periods': {'short': 5, 'medium': 20, 'long': 60},
    'rsi_period': 14,
    'bollinger_period': 20,
    'bollinger_std': 2,
    'volume_ma_period': 20,
    'atr_period': 14
}
 
# 从环境变量获取API密钥
API_KEY = os.environ.get("apikey", "123")
 
# 鉴权 Token 验证
def verify_auth_token(authorization: str = Header(None)):
    """
    验证Authorization Header中的Bearer Token
    """
    print(authorization)
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization Header")
 
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer":
        raise HTTPException(status_code=401, detail="Invalid Authorization scheme")
 
    # 使用环境变量中的API密钥进行验证
    if token != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid or Expired Token")
 
    return token
 
 
class StockAnalysisRequest(BaseModel):
    stock_code: str
    market_type: str = 'A'
    start_date: str = None
    end_date: str = None
 
 
def calculate_score(df):
    """
    计算评分
    """
    try:
        score = 0
        latest = df.iloc[-1]
        
        print(f"最新数据: MA5={latest.get('MA5')}, MA20={latest.get('MA20')}, MA60={latest.get('MA60')}")
        print(f"RSI={latest.get('RSI')}, MACD={latest.get('MACD')}, Signal={latest.get('Signal')}")
        print(f"Volume_Ratio={latest.get('Volume_Ratio')}")
 
        # 趋势得分（30分）
        if not pd.isna(latest.get('MA5')) and not pd.isna(latest.get('MA20')) and latest['MA5'] > latest['MA20']:
            score += 15
        if not pd.isna(latest.get('MA20')) and not pd.isna(latest.get('MA60')) and latest['MA20'] > latest['MA60']:
            score += 15
 
        # RSI得分（20分）
        if not pd.isna(latest.get('RSI')):
            if 30 <= latest['RSI'] <= 70:
                score += 20
            elif latest['RSI'] < 30:  # 超卖
                score += 15
 
        # MACD得分（20分）
        if not pd.isna(latest.get('MACD')) and not pd.isna(latest.get('Signal')) and latest['MACD'] > latest['Signal']:
            score += 20
 
        # 成交量得分（30分）
        if not pd.isna(latest.get('Volume_Ratio')):
            if latest['Volume_Ratio'] > 1.5:
                score += 30
            elif latest['Volume_Ratio'] > 1:
                score += 15
        
        print(f"最终评分: {score}")
        return score
    except Exception as e:
        print(f"计算评分时出错: {str(e)}")
        raise
 
 
def calculate_indicators(df):
    """
    计算技术指标
    """
    try:
        print("开始计算技术指标...")
        
        # 确保有足够的数据
        if len(df) < 60:
            raise ValueError(f"数据不足，需要至少60行数据，当前只有{len(df)}行")
        
        # 计算移动平均线
        df['MA5'] = df['close'].rolling(window=params['ma_periods']['short'], min_periods=1).mean()
        df['MA20'] = df['close'].rolling(window=params['ma_periods']['medium'], min_periods=1).mean()
        df['MA60'] = df['close'].rolling(window=params['ma_periods']['long'], min_periods=1).mean()
        print("移动平均线计算完成")
 
        # 计算RSI
        try:
            df['RSI'] = calculate_rsi(df['close'], params['rsi_period'])
            print("RSI计算完成")
        except Exception as e:
            print(f"RSI计算失败: {e}")
            df['RSI'] = 50.0  # 默认值
 
        # 计算MACD
        try:
            df['MACD'], df['Signal'], df['MACD_hist'] = calculate_macd(df['close'])
            print("MACD计算完成")
        except Exception as e:
            print(f"MACD计算失败: {e}")
            df['MACD'] = 0.0
            df['Signal'] = 0.0
            df['MACD_hist'] = 0.0
 
        # 计算布林带
        try:
            df['BB_upper'], df['BB_middle'], df['BB_lower'] = calculate_bollinger_bands(
                df['close'],
                params['bollinger_period'],
                params['bollinger_std']
            )
            print("布林带计算完成")
        except Exception as e:
            print(f"布林带计算失败: {e}")
            df['BB_upper'] = df['close'] * 1.02
            df['BB_middle'] = df['close']
            df['BB_lower'] = df['close'] * 0.98
 
        # 成交量分析
        try:
            df['Volume_MA'] = df['volume'].rolling(window=params['volume_ma_period'], min_periods=1).mean()
            df['Volume_Ratio'] = df['volume'] / df['Volume_MA']
            # 处理除零情况
            df['Volume_Ratio'] = df['Volume_Ratio'].fillna(1.0)
            df['Volume_Ratio'] = df['Volume_Ratio'].replace([np.inf, -np.inf], 1.0)
            print("成交量分析完成")
        except Exception as e:
            print(f"成交量分析失败: {e}")
            df['Volume_MA'] = df['volume']
            df['Volume_Ratio'] = 1.0
 
        # 计算ATR和波动率
        try:
            df['ATR'] = calculate_atr(df, params['atr_period'])
            df['Volatility'] = df['ATR'] / df['close'] * 100
            # 处理除零和无穷大
            df['Volatility'] = df['Volatility'].fillna(0.0)
            df['Volatility'] = df['Volatility'].replace([np.inf, -np.inf], 0.0)
            print("ATR和波动率计算完成")
        except Exception as e:
            print(f"ATR计算失败: {e}")
            df['ATR'] = df['close'] * 0.02
            df['Volatility'] = 2.0
 
        # 动量指标
        try:
            df['ROC'] = df['close'].pct_change(periods=10) * 100
            df['ROC'] = df['ROC'].fillna(0.0)
            df['ROC'] = df['ROC'].replace([np.inf, -np.inf], 0.0)
            print("ROC计算完成")
        except Exception as e:
            print(f"ROC计算失败: {e}")
            df['ROC'] = 0.0
        
        print("所有技术指标计算完成")
        return df
    except Exception as e:
        print(f"计算技术指标时出错: {str(e)}")
        raise
 
 
def _truncate_json_for_logging(json_obj, max_length=500):
    """裁断JSON对象用于日志记录，免日志过大"""
    json_str = json.dumps(json_obj)
    if len(json_str) <= max_length:
        return json_str
    return json_str[:max_length] + "..."
 
 
def get_stock_data(stock_code, market_type='A', start_date=None, end_date=None):
    """
    获取股票历史数据
    """
    try:
        # 清理股票代码格式
        original_code = stock_code
        if market_type == 'HK' and '港股' in stock_code:
            stock_code = stock_code.replace('港股', '')
            print(f"清理股票代码: {original_code} -> {stock_code}")
        
        print(f"开始获取股票数据: {stock_code}, 市场类型: {market_type}")
        print(f"日期范围: {start_date} 到 {end_date}")
        
        # 设置默认日期
        if not end_date:
            end_date = datetime.now().strftime('%Y-%m-%d')
        if not start_date:
            start_date = (datetime.now() - timedelta(days=120)).strftime('%Y-%m-%d')
        
        print(f"日期范围: {start_date} 到 {end_date}")
 
        # 根据市场类型获取数据
        if market_type == 'A':
            df = ak.stock_zh_a_hist(
                symbol=stock_code,
                start_date=start_date.replace('-', ''),
                end_date=end_date.replace('-', ''),
                adjust="qfq"
            )
        elif market_type == 'HK':
            # 港股代码格式处理
            if not stock_code.startswith('0') and len(stock_code) == 4:
                stock_code = '0' + stock_code
            
            df = None
            # 尝试多个港股API
            apis_to_try = [
                lambda: ak.stock_hk_hist(
                    symbol=stock_code,
                    start_date=start_date.replace('-', ''),
                    end_date=end_date.replace('-', ''),
                    adjust="qfq"
                ),
                lambda: ak.stock_hk_daily(
                    symbol=stock_code,
                    adjust="qfq"
                ),
                lambda: ak.stock_zh_a_hist(
                    symbol=stock_code,
                    start_date=start_date.replace('-', ''),
                    end_date=end_date.replace('-', ''),
                    adjust="qfq"
                )
            ]
            
            for i, api_func in enumerate(apis_to_try):
                try:
                    print(f"尝试港股API {i+1}...")
                    df = api_func()
                    if not df.empty:
                        print(f"港股API {i+1} 成功获取数据")
                        break
                except Exception as e:
                    print(f"港股API {i+1} 失败: {e}")
                    continue
            
            # 港股数据日期过滤
            if not df.empty:
                # 检查并处理日期列
                date_col = None
                for col in ['日期', 'Date', 'date', '交易日期']:
                    if col in df.columns:
                        date_col = col
                        break
                
                if date_col and date_col != '日期':
                    # 如果找到了日期列但不是'日期'，先重命名
                    df = df.rename(columns={date_col: '日期'})
                
                if '日期' in df.columns:
                    try:
                        df['日期'] = pd.to_datetime(df['日期'])
                        start_dt = pd.to_datetime(start_date)
                        end_dt = pd.to_datetime(end_date)
                        df = df[(df['日期'] >= start_dt) & (df['日期'] <= end_dt)]
                    except Exception as e:
                        print(f"日期过滤失败: {e}")
        elif market_type == 'US':
            df = ak.stock_us_hist(
                symbol=stock_code,
                start_date=start_date,
                end_date=end_date,
                adjust="qfq"
            )
        elif market_type == 'ETF':
            df = ak.fund_etf_hist_em(
                symbol=stock_code,
                period="daily",
                start_date=start_date.replace('-', ''),
                end_date=end_date.replace('-', ''),
                adjust="qfq"
            )
        elif market_type == 'LOF':
            df = ak.fund_lof_hist_em(
                symbol=stock_code,
                period="daily",
                start_date=start_date.replace('-', ''),
                end_date=end_date.replace('-', ''),
                adjust="qfq"
            )
        else:
            raise ValueError(f"不支持的市场类型: {market_type}")
        
        if df is None or df.empty:
            raise ValueError(f"未获取到股票 {stock_code} 的数据，请检查股票代码是否正确（市场类型: {market_type}）")
        
        print(f"原始数据行数: {len(df)}")
        print(f"原始数据列名: {list(df.columns)}")
 
        # 统一列名 - 处理不同的列名格式
        column_mapping = {
            "日期": "date", "Date": "date", "date": "date", "交易日期": "date",
            "开盘": "open", "Open": "open", "open": "open", "开盘价": "open",
            "收盘": "close", "Close": "close", "close": "close", "收盘价": "close",
            "最高": "high", "High": "high", "high": "high", "最高价": "high",
            "最低": "low", "Low": "low", "low": "low", "最低价": "low",
            "成交量": "volume", "Volume": "volume", "volume": "volume", "vol": "volume", "Vol": "volume",
            "成交额": "amount", "Amount": "amount", "amount": "amount"
        }
        
        # 只重命名存在的列
        rename_dict = {}
        for old_name, new_name in column_mapping.items():
            if old_name in df.columns:
                rename_dict[old_name] = new_name
        
        df = df.rename(columns=rename_dict)
        print(f"重命名后列名: {list(df.columns)}")
 
        # 确保日期格式正确
        if 'date' not in df.columns:
            # 如果没有date列，尝试使用索引作为日期
            if df.index.name or pd.api.types.is_datetime64_any_dtype(df.index):
                df = df.reset_index()
                df = df.rename(columns={df.columns[0]: 'date'})
            else:
                # 最后尝试：检查是否有其他可能的日期列
                date_candidates = [col for col in df.columns if any(keyword in col.lower() for keyword in ['date', 'time', '日期', '时间'])]
                if date_candidates:
                    df = df.rename(columns={date_candidates[0]: 'date'})
                else:
                    print(f"警告: 无法找到日期列，将使用第一列作为日期。可用列名: {list(df.columns)}")
                    if len(df.columns) > 0:
                        df = df.rename(columns={df.columns[0]: 'date'})
                    else:
                        raise ValueError(f"数据框为空或无列，无法处理")
        
        # 安全转换日期
        if 'date' in df.columns:
            try:
                df['date'] = pd.to_datetime(df['date'])
                print(f"日期列转换成功")
            except Exception as e:
                print(f"日期转换失败: {e}")
                raise ValueError(f"日期转换失败: {e}")
        else:
            raise ValueError(f"日期列处理失败，当前列名: {list(df.columns)}")
 
        # 数据类型转换
        numeric_columns = ['open', 'close', 'high', 'low', 'volume']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
 
        # 删除空值
        df = df.dropna(subset=['close'])  # 至少收盘价不能为空
        
        print(f"清理后数据行数: {len(df)}")
 
        return df.sort_values('date').reset_index(drop=True)
    except Exception as e:
        print(f"获取数据时发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        raise Exception(f"获取数据失败: {str(e)}")
 
 
def calculate_ema(series, period):
    """
    计算指数移动平均线
    """
    return series.ewm(span=period, adjust=False).mean()
 
 
def calculate_rsi(series, period):
    """
    计算RSI指标
    """
    try:
        delta = series.diff()
        gain = delta.where(delta > 0, 0).fillna(0)
        loss = -delta.where(delta < 0, 0).fillna(0)
 
        avg_gain = gain.rolling(window=period, min_periods=1).mean()
        avg_loss = loss.rolling(window=period, min_periods=1).mean()
 
        # 避免除零
        avg_loss = avg_loss.replace(0, 0.0001)
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        # 处理异常值
        rsi = rsi.fillna(50.0)
        rsi = rsi.replace([np.inf, -np.inf], 50.0)
        
        return rsi
    except Exception as e:
        print(f"RSI计算错误: {e}")
        return pd.Series([50.0] * len(series), index=series.index)
 
 
def calculate_macd(series, fast=12, slow=26, signal=9):
    """
    计算MACD指标
    """
    try:
        ema_fast = calculate_ema(series, fast)
        ema_slow = calculate_ema(series, slow)
        macd_line = ema_fast - ema_slow
        signal_line = calculate_ema(macd_line, signal)
        histogram = macd_line - signal_line
        
        # 处理NaN值
        macd_line = macd_line.fillna(0.0)
        signal_line = signal_line.fillna(0.0)
        histogram = histogram.fillna(0.0)
        
        return macd_line, signal_line, histogram
    except Exception as e:
        print(f"MACD计算错误: {e}")
        zeros = pd.Series([0.0] * len(series), index=series.index)
        return zeros, zeros, zeros
 
 
def calculate_bollinger_bands(series, period, std_dev):
    """
    计算布林带
    """
    middle = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std
 
    return upper, middle, lower
 
 
def calculate_atr(df, period):
    """
    计算ATR (Average True Range)
    """
    try:
        high = df['high']
        low = df['low']
        close = df['close'].shift(1)
 
        tr1 = high - low
        tr2 = abs(high - close)
        tr3 = abs(low - close)
 
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period, min_periods=1).mean()
        
        # 处理NaN值
        atr = atr.bfill().fillna(df['close'] * 0.02)
        
        return atr
    except Exception as e:
        print(f"ATR计算错误: {e}")
        return df['close'] * 0.02
 
 
def get_recommendation(score):
    """
    根据得分给出建议
    """
    if score >= 80:
        return '强烈推荐买入'
    elif score >= 60:
        return '建议买入'
    elif score >= 40:
        return '观望'
    elif score >= 20:
        return '建议卖出'
    else:
        return '强烈建议卖出'
 
 
def safe_float(value):
    """安全转换为float，处理NaN和无穷大值"""
    import numpy as np
    if pd.isna(value) or np.isinf(value):
        return None
    return float(value)

@app.post("/analyze-stock/")
async def analyze_stock(request: StockAnalysisRequest, auth_token: str = Depends(verify_auth_token)):
    try:
        print(f"开始分析股票: {request.stock_code}, 市场类型: {request.market_type}")
        
        # 获取股票数据
        stock_data = get_stock_data(
            request.stock_code,
            request.market_type,
            request.start_date,
            request.end_date
        )
        
        print(f"获取到数据行数: {len(stock_data)}")
        if len(stock_data) < 60:
            raise HTTPException(status_code=400, detail=f"数据不足，仅获取到{len(stock_data)}行数据，需要至少60行")
 
        # 计算技术指标
        stock_data = calculate_indicators(stock_data)
        print("技术指标计算完成")
 
        # 计算评分
        score = calculate_score(stock_data)
        print(f"评分计算完成: {score}")
 
        # 提取最新数据和前一天数据
        latest = stock_data.iloc[-1]
        prev = stock_data.iloc[-2] if len(stock_data) > 1 else latest
 
        # 生成技术分析摘要（处理NaN值）
        technical_summary = {
            "moving_averages": {
                "MA5": safe_float(latest['MA5']),
                "MA20": safe_float(latest['MA20']),
                "MA60": safe_float(latest['MA60']),
                "trend": "上升" if not pd.isna(latest['MA5']) and not pd.isna(latest['MA20']) and latest['MA5'] > latest['MA20'] else "下降"
            },
            "oscillators": {
                "RSI": safe_float(latest['RSI']),
                "MACD": safe_float(latest['MACD']),
                "Signal": safe_float(latest['Signal']),
                "ROC": safe_float(latest['ROC'])
            },
            "volatility": {
                "ATR": safe_float(latest['ATR']),
                "Volatility": safe_float(latest['Volatility']),
                "BB_upper": safe_float(latest['BB_upper']),
                "BB_lower": safe_float(latest['BB_lower'])
            },
            "volume": {
                "Volume": safe_float(latest['volume']),
                "Volume_MA": safe_float(latest['Volume_MA']),
                "Volume_Ratio": safe_float(latest['Volume_Ratio'])
            }
        }
 
        # 处理recent_data中的NaN值
        recent_data_raw = stock_data.tail(14).copy()
        # 将NaN值替换为None
        recent_data_raw = recent_data_raw.where(pd.notnull(recent_data_raw), None)
        recent_data = recent_data_raw.to_dict('records')
 
        # 生成报告
        report = {
            "stock_code": request.stock_code,
            "market_type": request.market_type,
            "analysis_date": datetime.now().strftime('%Y-%m-%d'),
            "score": int(score) if not pd.isna(score) else 0,
            "price": safe_float(latest['close']),
            "price_change": safe_float((latest['close'] - prev['close']) / prev['close'] * 100) if not pd.isna(latest['close']) and not pd.isna(prev['close']) else None,
            "ma_trend": 'UP' if not pd.isna(latest['MA5']) and not pd.isna(latest['MA20']) and latest['MA5'] > latest['MA20'] else 'DOWN',
            "rsi": safe_float(latest['RSI']),
            "macd_signal": 'BUY' if not pd.isna(latest['MACD']) and not pd.isna(latest['Signal']) and latest['MACD'] > latest['Signal'] else 'SELL',
            "volume_status": 'HIGH' if not pd.isna(latest['Volume_Ratio']) and latest['Volume_Ratio'] > 1.5 else 'NORMAL',
            "recommendation": get_recommendation(score)
        }
 
        print("分析完成，准备返回结果")
        # 返回结果
        return {
            "technical_summary": technical_summary,
            "recent_data": recent_data,
            "report": report
        }
 
    except HTTPException:
        raise
    except Exception as e:
        print(f"分析过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"分析失败: {str(e)}")
 
 
if __name__ == '__main__':
    import uvicorn
 
    # 这里是您需要修改为自己IP的地方（第370行）
    # 将"0.0.0.0"替换为您的本地IP地址，或者保持"0.0.0.0"让服务监听所有网络接口
    # 端口号8020需要与您之前尝试连接的端口一致
    uvicorn.run(app, host="0.0.0.0", port=8023)
    #启动命令source venv/bin/activate && python stockserver.py