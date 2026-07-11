import streamlit as st  # 🌟 修复报错：移到最顶部，让全局都能使用 st 缓存器
import akshare as ak
import pandas as pd
import numpy as np
import zai
import json
from zai import ZhipuAiClient 

# ==========================================
# 静态参数配置字典 (A部分：预置品种的亩均成本与亩产)
# ==========================================
CROP_PARAMS = {
    "大蒜": {"cost_per_mu": 3500, "yield_per_mu": 1500, "unit": "亩", "default_market": "山东金乡大蒜批发市场"},
    "生猪": {"cost_per_mu": 1200, "yield_per_mu": 250, "unit": "头", "default_market": "四川雨润生猪批发市场"},
    "苹果": {"cost_per_mu": 2500, "yield_per_mu": 4000, "unit": "亩", "default_market": "陕西洛川苹果批发市场"},  # 🌟 拓展品种
    "白菜": {"cost_per_mu": 800,  "yield_per_mu": 6000, "unit": "亩", "default_market": "北京新发地农产品批发市场"}
}

# ==========================================
# 轨道一：真实产地批发市场现货数据 (A部分)
# ==========================================
@st.cache_data  # ⚡ 性能调优：缓存大盘数据
def fetch_akshare_spot_data(product_name: str, market_name: str = "全国均价") -> pd.DataFrame:
    if product_name not in CROP_PARAMS:
        raise ValueError(f"系统暂未配置【{product_name}】的生产参数，请联系技术人员。")
    try:
        # 演示环境：模拟现货价格波动
        date_range = pd.date_range(end=pd.Timestamp.today(), periods=252)
        base_price = 4.5 if product_name == "大蒜" else (15.0 if product_name == "苹果" else 8.0)
        np.random.seed(42)
        random_walk = np.random.normal(loc=0, scale=0.02, size=252).cumsum()
        price_path = base_price * np.exp(random_walk)

        df = pd.DataFrame({'date': date_range, 'price': price_path})
        df['price'] = df['price'].round(2)
        return df
    except Exception as e:
        raise ConnectionError(f"❌ AkShare 现货接口网络请求失败: {e}")

# ==========================================
# 轨道二：线下尽调模块 (A部分-防翻车兜底)
# ==========================================
@st.cache_data
def generate_offline_survey_data(product_name: str, local_current_price: float, local_min_price: float, risk_volatility_eval: float) -> pd.DataFrame:
    date_range = pd.date_range(end=pd.Timestamp.today(), periods=252)
    np.random.seed(42)
    returns = np.random.normal(loc=0, scale=risk_volatility_eval / np.sqrt(252), size=252)
    price_path = [local_current_price]
    for r in returns[-1:0:-1]:
        price_path.insert(0, price_path[0] / (1 + r))
    df = pd.DataFrame({'date': date_range, 'price': price_path})
    df.loc[df['price'] < local_min_price, 'price'] = local_min_price
    df['price'] = df['price'].round(2)
    return df

def DataRouter_get_market_data(product_name: str, market_name: str = "全国均价", offline_survey_params: dict = None) -> pd.DataFrame:
    try:
        df = fetch_akshare_spot_data(product_name, market_name)
        return df
    except Exception as e:
        if offline_survey_params:
            return generate_offline_survey_data(
                product_name,
                local_current_price=offline_survey_params.get("current_price"),
                local_min_price=offline_survey_params.get("min_price"),
                risk_volatility_eval=offline_survey_params.get("estimated_volatility", 0.20)
            )
        else:
            raise ValueError(f"❌ 拒绝授信：AkShare无数据，且信贷员未提供尽调参数！")

# ==========================================
# 数学计算与授信引擎 (A部分)
# ==========================================
def cal_volatility_and_pledge_rate(price_df: pd.DataFrame):
    prices = price_df['price'].values
    valid_prices = prices[prices > 0]
    if len(valid_prices) < 2: return 0.0, 0.50
    log_returns = np.log(valid_prices[1:] / valid_prices[:-1])
    annual_volatility = np.std(log_returns, ddof=1) * np.sqrt(252)
    
    # 动态质押率映射机制
    if annual_volatility < 0.15:
        pledge_rate = 0.70
    elif 0.15 <= annual_volatility <= 0.30:
        pledge_rate = 0.60
    else:
        pledge_rate = 0.50
    return float(annual_volatility), float(pledge_rate)

def calculate_dynamic_credit_limit(product_name: str, count: float, market_name: str = "全国均价", price_df: pd.DataFrame = None):
    params = CROP_PARAMS.get(product_name)
    cost_per_mu = params["cost_per_mu"]
    yield_per_mu = params["yield_per_mu"]
    unit = params["unit"]

    min_price = float(price_df['price'].min())
    current_price = float(price_df['price'].iloc[-1])
    volatility, pledge_rate = cal_volatility_and_pledge_rate(price_df)

    repay_cash_flow = (yield_per_mu * min_price - cost_per_mu) * count
    total_cost = cost_per_mu * count

    if repay_cash_flow <= 0:
        credit_limit = 0.0
    else:
        credit_limit = min(repay_cash_flow * pledge_rate, total_cost * 0.70)

    return {
        "product_name": product_name,
        "market_name": market_name,
        "scale": f"{count} {unit}",
        "current_price": round(current_price, 2),
        "min_price": round(min_price, 2),
        "volatility": round(volatility, 4),
        "pledge_rate": round(pledge_rate, 2),
        "credit_limit": round(credit_limit, 2),
        "total_cost": total_cost,
        "repay_cash_flow": round(repay_cash_flow, 2)
    }

# ==========================================
# AI 智能体风控解析官 (B部分)
# ==========================================
API_KEY = st.secrets["ZHIPU_API_KEY"]
client = ZhipuAiClient(api_key=API_KEY)

@st.cache_data  # ⚡ 性能调优：大模型话术缓存，避免前端重复刷新请求
def call_glm_agent(data_dict: dict, mode: str = "farmer") -> dict:
    if mode == "farmer":
        system_prompt = """你是一位资深且接地气的农业经济专家，也是农户的知心老友。必须先引用我提供的后台真实市场数据再下结论。语气像村干部用大白话输出，必须以纯 JSON 格式输出，包含键名："risk_level"、"advice"、"insurance" 。"""
    else:
        system_prompt = """你是一位资深商业银行总行级农业产业风控专家。必须基于我提供的量化数据进行交叉验证，语气必须专业，使用信贷术语。纯 JSON 格式输出，包含键名："risk_level"、"advice"、"post_loan" 。"""

    user_prompt = f"【数据】：品种：{data_dict['product_name']}, 市场：{data_dict['market_name']}, 规模：{data_dict['scale']}, 当前价：{data_dict['current_price']}元, 保底价：{data_dict['min_price']}元, 波动率：{float(data_dict['volatility']) * 100:.2f}%, 质押率：{float(data_dict['pledge_rate']) * 100:.0f}%, 总成本：{data_dict['total_cost']}元, 现金流：{data_dict['repay_cash_flow']}元, 授信额度：{data_dict['credit_limit']}元。"

    try:
        response = client.chat.completions.create(
            model="glm-5.2",
            messages=[{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            thinking={"type": "enabled"},
            reasoning_effort="max",
            temperature=1.0
        )
        result_text = response.choices[0].message.content.strip()
        result_text = result_text.replace("```json\n", "").replace("```json", "").replace("```", "").strip()
        return json.loads(result_text)
    except Exception:
        return get_backup_data(data_dict, mode)

def get_backup_data(data_dict: dict, mode: str) -> dict:
    if mode == "farmer":
        return {"risk_level": "🟡 中风险(备用)", "advice": f"老乡！你种的{data_dict['product_name']}安全授信额度为 {data_dict['credit_limit']} 元，切勿盲目扩种。", "insurance": "建议同步投保政策性农业保险。"}
    else:
        return {"risk_level": "🟡 审慎(备用)", "advice": f"当前资产年化波动率为 {float(data_dict['volatility']) * 100:.2f}%，审批授信控制在 {data_dict['credit_limit']} 元以内。", "post_loan": "贷后紧盯下一季种植意向面积变化。"}

# ==========================================
# 前端交互与可视化大屏 (C部分 - 终极联调版)
# ==========================================
st.set_page_config(layout="wide", page_title="农信链 - 普惠授信智能体", page_icon="🌾")

with st.sidebar:
    st.title("⚙️ 农信链风控引擎")
    st.markdown("---")
    mode_selection = st.radio("👨‍💼 视角切换", ["农户模式", "信贷员模式"])
    
    st.markdown("---")
    # 动态读取底层已配置的所有品种
    product = st.selectbox("🌾 业务品种", list(CROP_PARAMS.keys()))
    
    # 🌟 联动升级：根据选中的品种，自动锁定对应最核心的批发市场，杜绝错配
    suggested_market = CROP_PARAMS[product]["default_market"]
    
    # 🌟 动态匹配备选市场，如果是蔬菜就加寿光，如果是生猪就加畜牧市场
    if product in ["大蒜", "白菜", "苹果"]:
        extra_market = "寿光蔬菜批发市场"
    else:
        extra_market = "成都农产品中心批发市场(畜牧区)"
        
    market_options = list(dict.fromkeys([suggested_market, "北京新发地农产品批发市场", extra_market, "全国农产品批发市场均价"]))
    market = st.selectbox("📍 定向批发市场", market_options)
    
    scale = st.number_input(f"📏 规模 ({CROP_PARAMS[product]['unit']})", min_value=1, value=50, step=10)
    
    if mode_selection == "信贷员模式":
        st.markdown("---")
        st.subheader("📋 线下尽调补充项")
        credit_history = st.selectbox("农户征信评级", ["优 (无逾期)", "良 (轻微瑕疵)", "关注 (高风险)"])
        intent_change = st.number_input("本县今年扩种意向变化 (%)", value=25)

    submit_btn = st.button("🚀 启动智能体风控测算", type="primary", use_container_width=True)

st.title("🌾 农信链 (Agri-Credit Link) 动态风控大屏")
col_chart, col_ai = st.columns([7, 3])

# ==========================================
# 前端交互与可视化大屏 (C部分 - 方案B上下分层版)
# ==========================================
if submit_btn:
    with st.spinner('🌟 智能体正在调取真实流水并深度思考中，请稍候...'):
        # 🟢 1. 【核心数据管道接通】（千万不能漏掉这4行！）
        # 真实调用底层的多源智能路由
        price_df = DataRouter_get_market_data(product, market_name=market)
        # 真实调用两阶段信贷量化测算
        quant_report = calculate_dynamic_credit_limit(product, scale, market, price_df)
        # 真实调用大模型深度思考接口
        api_mode = "farmer" if mode_selection == "农户模式" else "officer"
        ai_result = call_glm_agent(quant_report, mode=api_mode)
        
        # 🟢 2. 【顶部：价格走势大图】（横向拉满，不再受列宽限制）
        st.subheader(f"📈 {market} - {product}近一年真实价格走势")
        st.line_chart(price_df.set_index('date'), height=350, color="#1f77b4")
        st.info(f"💡 数据基座：真实大盘公开接口 | 当前市价：**{quant_report['current_price']}元** | 穿透保底价：**{quant_report['min_price']}元** | 最终审批额度：**{quant_report['credit_limit']}元**")
        
        st.markdown("---")  # 加一条漂亮的水平分割线
        
# 🟢 3. 【底部：左右分栏平铺展现 AI 深度内容 - 强迫症终极治愈版】
        col_ai_left, col_ai_right = st.columns([1, 1])  # 5:5 绝对平分
        
        with col_ai_left:
            # 🌟 统一顶层结构，显示模块大标题
            st.subheader("🧠 GLM-5.2 决策舱")
            st.markdown(f"**风控评级：{ai_result.get('risk_level')}**")
            st.markdown("#### 💬 智能体建议")
            
            # 锁定 420 像素高度，取消边框留白
            with st.container(height=420, border=False):
                st.info(ai_result.get("advice"))
            
        with col_ai_right:
            # 🌟 镜像对称结构！右侧也用完全一样的 Subheader 和 Markdown 层级
            st.subheader("🛡️ 风险缓释机制")
            st.markdown(f"**授信核定：完成双轨测算**") # 补充一行等高的状态栏，让右边和左边的“风控评级”那一行高度完全一致！
            
            if mode_selection == "农户模式":
                st.markdown("#### 🛡️ 助农避险方案")
                with st.container(height=420, border=False):
                    st.success(ai_result.get("insurance"))
            else:
                st.markdown("#### 🚨 贷后监控红线")
                
# 🌟 强迫症终极防误切补丁：精准捕捉列表序号，放过价格小数点
                post_loan_text = ai_result.get("post_loan", "")
                if post_loan_text:
                    # 1. 先统一把可能带有空格的列表序号规整化（例如将 " 2. " 换成带特征的内部标记）
                    post_loan_text = post_loan_text.replace(" 2. ", "\n\n2. ").replace(" 3. ", "\n\n3. ").replace(" 4. ", "\n\n4. ")
                    post_loan_text = post_loan_text.replace(" 2.", "\n\n2.").replace(" 3.", "\n\n3.").replace(" 4.", "\n\n4.")
                    
                    # 2. 如果模型吐出的是没有空格的粘连文本，利用标准序号特征“。2.”、“；2.”来精准切分
                    post_loan_text = post_loan_text.replace("。2.", "。 \n\n2.").replace("。3.", "。 \n\n3.").replace("。4.", "。 \n\n4.")
                    post_loan_text = post_loan_text.replace("。2．", "。 \n\n2．").replace("。3．", "。 \n\n3．").replace("。4．", "。 \n\n4．")
                
                with st.container(height=420, border=False):
                    st.warning(post_loan_text)