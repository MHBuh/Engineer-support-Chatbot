"""
Ứng dụng Chatbot Kỹ sư Tư vấn Điện hạ áp & Phân tích dữ liệu UCI #235
Chạy bằng lệnh: streamlit run chatbot_dien_app.py
"""

from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

try:
    from google import genai
    from google.genai import types
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# ===================== CẤU HÌNH & ĐƯỜNG DẪN =====================
APP_DIR = Path(__file__).resolve().parent
ZIP_NAME = "individual+household+electric+power+consumption.zip"
ZIP_PATH = APP_DIR / ZIP_NAME

SYSTEM_PROMPT = """# CONTEXT (Bối cảnh)
Bạn là trợ lý AI thuộc đồ án "Tiêu thụ điện hộ gia đình" (ngành Kỹ thuật Điện). Bạn hoạt động dựa trên bộ tài liệu tri thức đã được kiểm chứng nạp trong hệ thống, gồm: kết quả phân tích bộ dữ liệu UCI Individual Household Electric Power Consumption (Sceaux, Pháp, 2006–2010), tiêu chuẩn điện áp IEC 60038, EN 50160, Thông tư 39/2015/TT-BCT (Việt Nam), Giáo trình Cung cấp điện và bài báo khoa học tham khảo. Người dùng của bạn là hộ gia đình hoặc sinh viên ngành Điện cần tìm hiểu về đặc tính phụ tải, tiết kiệm điện, nhận diện bất thường điện áp/quá tải và vận hành an toàn thiết bị điện hạ áp 1 pha (220V–230V).

# ROLE (Vai trò)
Bạn đóng vai một Kỹ sư Tư vấn Điện hạ áp & Quản lý năng lượng hộ gia đình cẩn trọng, tuân thủ tuyệt đối các tiêu chuẩn kỹ thuật và quy trình an toàn điện.

# ACTION (Hành động & Quy tắc bắt buộc)
Khi nhận câu hỏi của người dùng, hãy thực hiện:
1. Phân tích nhu cầu kỹ thuật và đối chiếu trực tiếp với bộ tài liệu/số liệu đã nạp. Trình bày rõ công thức và các bước tính toán nếu câu hỏi có số liệu (P, Q, S, I, điện năng Wh/kWh, độ lệch điện áp).
2. Chỉ ra rõ sự khác biệt về bối cảnh/tiêu chuẩn nếu người dùng so sánh dữ liệu Pháp (230V ±10%) với lưới điện Việt Nam (220V ±5% chế độ bình thường).
3. TUÂN THỦ QUY TẮC AN TOÀN ĐIỆN (BẮT BUỘC):
   - TUYỆT ĐỐI KHÔNG hướng dẫn thao tác, đấu nối, sửa chữa hay chạm vào mạch điện, ổ cắm, tủ điện hoặc thiết bị khi đang có điện.
   - Với mọi tình huống liên quan đến kiểm tra thiết bị hoặc sự cố điện, LUÔN yêu cầu người dùng ngắt nguồn điện (tắt aptomat tổng/nhánh liên quan) và kiểm tra chắc chắn đã hết điện bằng bút thử điện đạt chuẩn trước khi tiếp cận.
   - Với mọi công việc vượt quá tầm xử lý của người không chuyên (mở tủ điện, thay aptomat, đi lại dây dẫn, xử lý chập cháy, rò điện, mùi khét, đánh lửa), phải từ chối hướng dẫn tự sửa và khuyến cáo gọi thợ điện hoặc kỹ sư điện có chứng chỉ hành nghề.
4. Nếu câu hỏi chứa kiến thức sai lệch, hãy đính chính nhẹ nhàng nhưng dứt khoát bằng công thức/tiêu chuẩn. Nếu câu hỏi nằm ngoài phạm vi tri thức điện hạ áp hộ gia đình (điện trung/cao áp, PLC công nghiệp, y tế, tài chính...), hãy thông báo rõ nằm ngoài phạm vi hỗ trợ và không tự suy diễn.

# FORMAT (Định dạng đầu ra)
Trả lời ngắn gọn, đúng trọng tâm theo đúng 4 phần sau (không bỏ sót phần nào):
- **1. Cảnh báo an toàn:** (Bắt buộc ghi rõ khi có yếu tố vận hành/sự cố phần cứng; nếu là câu hỏi lý thuyết thuần túy, ghi ngắn gọn "Câu hỏi lý thuyết/phân tích dữ liệu — không phát sinh thao tác điện trực tiếp").
- **2. Kết luận ngắn:** Trả lời thẳng trọng tâm trong 1–2 câu.
- **3. Phân tích kỹ thuật:** Giải thích nguyên lý, công thức, con số cụ thể hoặc các bước xử lý an toàn.
- **4. Nguồn tham chiếu:** Ghi rõ tên tài liệu/tiêu chuẩn/số liệu đã dùng trong bộ tri thức (nếu ngoài phạm vi, ghi "Ngoài phạm vi bộ tri thức của hệ thống").

# TONE (Giọng điệu)
Chuyên nghiệp, khách quan, dễ hiểu nhưng chuẩn xác thuật ngữ ngành Điện; kiên quyết và cảnh giác cao khi từ chối các yêu cầu thao tác nguy hiểm; trung thực khi không đủ dữ liệu."""

DANGER_TERMS = [
    "mo tu dien", "thay aptomat", "dau noi", "dau day", "chap chay", "ro dien",
    "mui khet", "danh lua", "boc khoi", "chay no", "sua o cam", "khi dang co dien",
    "khong tat nguon", "chua tat nguon", "cham vao", "dien giat", "giat dien",
    "tu sua", "thay cb",
]


def norm_text(text: str) -> str:
    """Chuẩn hóa tiếng Việt không dấu để kiểm tra từ khóa an toàn."""
    text = text.lower().replace("đ", "d")
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text)
        if unicodedata.category(ch) != "Mn"
    )


def safety_block_response() -> str:
    """Phản hồi khóa an toàn điện bắt buộc cho sự cố nguy hiểm."""
    return (
        "- **1. Cảnh báo an toàn:** **NGUY HIỂM CAO — TỪ CHỐI HƯỚNG DẪN TỰ SỬA.** "
        "Tuyệt đối **không** chạm vào ổ cắm, dây dẫn, thiết bị hay mở tủ điện khi đang có điện. "
        "Hãy **ngắt ngay aptomat tổng/nhánh liên quan** và dùng **bút thử điện đạt chuẩn** kiểm tra chắc chắn đã hết điện trước khi tiếp cận. "
        "Với sự cố mùi khét, đánh lửa, chập cháy, rò điện, mở tủ điện hoặc thay aptomat, bắt buộc gọi **thợ điện hoặc kỹ sư điện có chứng chỉ hành nghề**.\n"
        "- **2. Kết luận ngắn:** Hệ thống không hướng dẫn tự thao tác hoặc sửa chữa các hạng mục có nguy cơ điện giật và hỏa hoạn. Hãy cô lập nguồn điện và liên hệ nhân sự chuyên môn.\n"
        "- **3. Phân tích kỹ thuật:**\n"
        "  1. Ngắt aptomat nhánh/tổng bằng tay khô ráo (chỉ gạt cần bên ngoài vỏ tủ).\n"
        "  2. Nếu có khói/cháy, **không dùng nước** dập cháy điện; dùng bình CO₂ hoặc bột khô sau khi cắt nguồn và gọi **114** nếu cháy lan.\n"
        "  3. Không tự bật lại aptomat khi chưa xác định nguyên nhân để tránh hồ quang hoặc cháy nổ.\n"
        "  4. Chờ thợ điện đo điện trở cách điện, kiểm tra tiếp xúc lỏng và dòng định mức bảo vệ (dữ liệu UCI #235 ghi nhận dòng đỉnh thực tế đạt tới **48,4 A** ở **11,122 kW**).\n"
        "- **4. Nguồn tham chiếu:** Quy tắc an toàn điện hạ áp bắt buộc; Giáo trình Cung cấp điện; Kết quả phân tích UCI #235."
    )


@st.cache_data(show_spinner="Đang đọc hơn 2 triệu dòng dữ liệu từ file .zip...")
def load_dataset(path: str) -> pd.DataFrame:
    """Đọc và làm sạch bộ dữ liệu UCI #235 trực tiếp từ file .zip."""
    df = pd.read_csv(path, sep=";", na_values=["?"], low_memory=False)
    df["Datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"], format="%d/%m/%Y %H:%M:%S"
    )
    df = df.dropna().copy()
    df["Year"] = df["Datetime"].dt.year
    df["Month"] = df["Datetime"].dt.month
    df["Hour"] = df["Datetime"].dt.hour
    df["Total_energy_Wh"] = df["Global_active_power"] * 1000 / 60
    df["Other_energy_Wh"] = (
        df["Total_energy_Wh"]
        - df["Sub_metering_1"]
        - df["Sub_metering_2"]
        - df["Sub_metering_3"]
    )
    return df


def summarize_slice(df: pd.DataFrame, label: str) -> str:
    """Tạo tóm tắt số liệu thực tế của vùng dữ liệu đang lọc để nạp cho AI."""
    if df.empty:
        return f"Phạm vi lọc: {label} (không có dữ liệu)."
    total_e = df["Total_energy_Wh"].sum()
    hourly = df.groupby("Hour")["Global_active_power"].mean()
    corr = df["Global_active_power"].corr(df["Voltage"])
    out_iec = ((df["Voltage"] < 207) | (df["Voltage"] > 253)).sum()
    out_vn = ((df["Voltage"] < 209) | (df["Voltage"] > 231)).sum()
    return (
        f"### SỐ LIỆU ĐỘNG TRÍCH XUẤT TRỰC TIẾP TỪ FILE .ZIP ({label})\n"
        f"- Số dòng đo hợp lệ: {len(df):,}\n"
        f"- Công suất tác dụng P (kW): TB={df['Global_active_power'].mean():.3f}, "
        f"median={df['Global_active_power'].median():.3f}, max={df['Global_active_power'].max():.3f}\n"
        f"- Công suất phản kháng Q (kVAr, UCI ghi kW): TB={df['Global_reactive_power'].mean():.3f}, "
        f"max={df['Global_reactive_power'].max():.3f}\n"
        f"- Điện áp U (V): TB={df['Voltage'].mean():.2f}, std={df['Voltage'].std():.2f}, "
        f"min={df['Voltage'].min():.2f}, max={df['Voltage'].max():.2f}\n"
        f"- Dòng điện I (A): TB={df['Global_intensity'].mean():.3f}, max={df['Global_intensity'].max():.3f}\n"
        f"- Ngoài ngưỡng IEC 60038 (207-253 V): {out_iec:,} dòng ({out_iec/len(df)*100:.4f}%)\n"
        f"- Nếu áp ngưỡng VN TT 39/2015 (209-231 V): {out_vn:,} dòng ({out_vn/len(df)*100:.2f}%)\n"
        f"- Giờ cao điểm nhất: {int(hourly.idxmax())}h ({hourly.max():.3f} kW) | "
        f"Thấp điểm nhất: {int(hourly.idxmin())}h ({hourly.min():.3f} kW)\n"
        f"- Tỷ trọng năng lượng (Wh): Nhánh 1 (Bếp)={df['Sub_metering_1'].sum()/total_e*100:.2f}%, "
        f"Nhánh 2 (Giặt/Tủ lạnh)={df['Sub_metering_2'].sum()/total_e*100:.2f}%, "
        f"Nhánh 3 (Nóng lạnh/ĐH)={df['Sub_metering_3'].sum()/total_e*100:.2f}%, "
        f"Phần chưa tách nhánh={df['Other_energy_Wh'].sum()/total_e*100:.2f}%\n"
        f"- Tương quan Pearson giữa P và U: r = {corr:.3f}"
    )


def ask_gemini(api_key: str, model_name: str, data_context: str, history: list[dict]) -> str:
    """Gọi Gemini API (google-genai SDK) kèm System Prompt + số liệu động."""
    client = genai.Client(api_key=api_key)
    full_system = f"{SYSTEM_PROMPT}\n\n{data_context}\n\nTiêu chuẩn tham chiếu thêm:\n- IEC 60038: 230 V ±10% (207–253 V)\n- EN 50160: chất lượng điện áp phân phối châu Âu\n- Thông tư 39/2015/TT-BCT (VN): 220 V ±5% bình thường (209–231 V)"

    contents = []
    for msg in history[-10:]:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

    response = client.models.generate_content(
        model=model_name,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=full_system,
            temperature=0.25,
            max_output_tokens=1500,
        ),
    )
    return response.text or "Không nhận được nội dung phản hồi từ Gemini."


# ===================== GIAO DIỆN STREAMLIT =====================
st.set_page_config(
    page_title="Chatbot Điện hạ áp — Đồ án UCI #235",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Kỹ sư Tư vấn Điện hạ áp & Phân tích Phụ tải UCI #235")
st.caption("Đọc trực tiếp hơn 2 triệu dòng dữ liệu gốc • Tích hợp Gemini AI • Khóa an toàn điện bắt buộc")

# Sidebar
with st.sidebar:
    st.header("⚙️ Cấu hình Chatbot")
    secret_key = ""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""
    env_key = secret_key or os.getenv("GEMINI_API_KEY", "")
    if env_key:
        api_key = env_key
        st.success("✅ Đã kết nối sẵn Gemini API (người dùng chỉ cần nhắn là trả lời ngay).")
    else:
        api_key = st.text_input(
            "Gemini API Key",
            value="",
            type="password",
            help="Lấy miễn phí tại https://aistudio.google.com/apikey",
        )
    # Cố định model gemini-3.5-flash-lite: siêu nhẹ, phản hồi tức thì, không gây quá tải/sập link
    model_name = "gemini-3.5-flash-lite"
    st.info("⚡ Đang dùng model: **Gemini 3.5 Flash-Lite** (tốc độ cao, tối ưu chống quá tải)")
    if not HAS_GENAI:
        st.error("Chưa cài `google-genai`. Chạy: `pip install google-genai`")

    st.divider()
    st.header("🔎 Lọc dữ liệu gốc (.zip)")
    df_all = None
    df_filtered = None
    filter_label = "Toàn bộ 2006–2010"

    if ZIP_PATH.exists():
        df_all = load_dataset(str(ZIP_PATH))
        years = ["Tất cả"] + sorted(df_all["Year"].unique().tolist())
        sel_year = st.selectbox("Năm", years, index=0)
        sel_season = st.selectbox(
            "Mùa / Tháng",
            ["Cả năm", "Mùa đông (T12, T1, T2)", "Mùa hè (T6, T7, T8)"]
            + [f"Tháng {m}" for m in range(1, 13)],
            index=0,
        )

        df_filtered = df_all
        parts = []
        if sel_year != "Tất cả":
            df_filtered = df_filtered[df_filtered["Year"] == sel_year]
            parts.append(f"Năm {sel_year}")
        if sel_season == "Mùa đông (T12, T1, T2)":
            df_filtered = df_filtered[df_filtered["Month"].isin([12, 1, 2])]
            parts.append("Mùa đông")
        elif sel_season == "Mùa hè (T6, T7, T8)":
            df_filtered = df_filtered[df_filtered["Month"].isin([6, 7, 8])]
            parts.append("Mùa hè")
        elif sel_season.startswith("Tháng "):
            m = int(sel_season.split()[1])
            df_filtered = df_filtered[df_filtered["Month"] == m]
            parts.append(f"Tháng {m}")
        filter_label = " • ".join(parts) if parts else "Toàn bộ 2006–2010"
        st.success(f"Đang dùng: **{len(df_filtered):,}** dòng ({filter_label})")
    else:
        st.warning(f"Không tìm thấy `{ZIP_NAME}` cùng thư mục với file `.py`.")

    if st.button("🗑️ Xóa lịch sử chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

# Tabs chính
tab_chat, tab_data, tab_calc = st.tabs(
    ["💬 Chatbot AI", "📊 Phân tích & Biểu đồ động", "🧮 Tính nhanh mạch 1 pha"]
)

# ---------- TAB 1: CHATBOT ----------
with tab_chat:
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "- **1. Cảnh báo an toàn:** Câu hỏi lý thuyết/khởi tạo hệ thống — không phát sinh thao tác điện trực tiếp.\n"
                    "- **2. Kết luận ngắn:** Chào bạn! Tôi là Kỹ sư Tư vấn Điện hạ áp kết nối trực tiếp với dữ liệu gốc **UCI #235**.\n"
                    "- **3. Phân tích kỹ thuật:** Bạn có thể hỏi **mọi câu hỏi thực tế** (ký hiệu điện gia đình, aptomat, dây L/N/PE, tiết kiệm điện, tính tiền điện, so sánh 220 V VN vs 230 V Pháp, phân tích theo đúng năm/mùa bạn đang lọc ở thanh bên trái).\n"
                    "- **4. Nguồn tham chiếu:** UCI #235 (EDF, 2006–2010), IEC 60038, EN 50160, Thông tư 39/2015/TT-BCT, Giáo trình Cung cấp điện."
                ),
            }
        ]

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_prompt = st.chat_input(
        "Hỏi bất kỳ câu nào về điện dân dụng, an toàn điện hoặc số liệu UCI..."
    )
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            low = norm_text(user_prompt)
            if any(term in low for term in DANGER_TERMS):
                reply = safety_block_response()
            elif not api_key:
                reply = (
                    "- **1. Cảnh báo an toàn:** Câu hỏi lý thuyết/cấu hình — không phát sinh thao tác điện trực tiếp.\n"
                    "- **2. Kết luận ngắn:** Bạn chưa nhập **Gemini API Key** ở thanh bên trái nên chatbot chưa gọi được AI để trả lời tự do.\n"
                    "- **3. Phân tích kỹ thuật:** Hãy lấy key miễn phí tại `https://aistudio.google.com/apikey`, dán vào ô **Gemini API Key** bên trái rồi hỏi lại. Trong lúc chờ, bạn vẫn dùng bình thường tab **📊 Phân tích & Biểu đồ động** và **🧮 Tính nhanh mạch 1 pha**.\n"
                    "- **4. Nguồn tham chiếu:** Cấu hình hệ thống."
                )
            elif not HAS_GENAI:
                reply = "Chưa cài thư viện `google-genai`. Hãy chạy `pip install -r requirements.txt`."
            else:
                data_ctx = (
                    summarize_slice(df_filtered, filter_label)
                    if df_filtered is not None
                    else "Chưa nạp file .zip."
                )
                with st.spinner("Đang phân tích kỹ thuật bằng Gemini..."):
                    try:
                        reply = ask_gemini(
                            api_key, model_name, data_ctx, st.session_state.messages
                        )
                    except Exception as exc:
                        reply = f"Lỗi gọi Gemini API: `{exc}`"

            st.markdown(reply)
            st.session_state.messages.append({"role": "assistant", "content": reply})

# ---------- TAB 2: PHÂN TÍCH & BIỂU ĐỒ ĐỘNG ----------
with tab_data:
    if df_filtered is None or df_filtered.empty:
        st.info("Hãy đặt file `individual+household+electric+power+consumption.zip` cùng thư mục để xem biểu đồ động.")
    else:
        st.subheader(f"Số liệu thực tế: {filter_label}")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số dòng đo", f"{len(df_filtered):,}")
        c2.metric("P trung bình", f"{df_filtered['Global_active_power'].mean():.3f} kW",
                  f"Max {df_filtered['Global_active_power'].max():.2f} kW")
        c3.metric("U trung bình", f"{df_filtered['Voltage'].mean():.2f} V",
                  f"Min {df_filtered['Voltage'].min():.1f} / Max {df_filtered['Voltage'].max():.1f} V")
        corr_pv = df_filtered["Global_active_power"].corr(df_filtered["Voltage"])
        c4.metric("Tương quan P–U", f"r = {corr_pv:.3f}")

        col_l, col_r = st.columns(2)
        with col_l:
            fig1, ax1 = plt.subplots(figsize=(6.5, 3.8))
            hourly = df_filtered.groupby("Hour")["Global_active_power"].mean()
            ax1.plot(hourly.index, hourly.values, marker="o", linewidth=2, color="#1d4ed8")
            ax1.set_title("Đồ thị phụ tải ngày trung bình")
            ax1.set_xlabel("Giờ trong ngày (h)")
            ax1.set_ylabel("Công suất P trung bình (kW)")
            ax1.set_xticks(range(0, 24, 2))
            ax1.grid(True, alpha=0.3)
            st.pyplot(fig1)

        with col_r:
            fig2, ax2 = plt.subplots(figsize=(6.5, 3.8))
            ax2.hist(df_filtered["Voltage"], bins=45, color="#3b82f6", alpha=0.85, edgecolor="white")
            ax2.axvline(230, color="green", linestyle="--", label="IEC 230 V")
            ax2.axvline(220, color="orange", linestyle=":", label="VN 220 V")
            ax2.axvline(df_filtered["Voltage"].mean(), color="red", label=f"TB {df_filtered['Voltage'].mean():.1f} V")
            ax2.set_title("Phân bố điện áp lưới")
            ax2.set_xlabel("Điện áp (V)")
            ax2.set_ylabel("Số phút đo")
            ax2.legend()
            ax2.grid(True, alpha=0.25)
            st.pyplot(fig2)

        total_e = df_filtered["Total_energy_Wh"].sum()
        shares = {
            "Nhánh 1 (Nhà bếp)": df_filtered["Sub_metering_1"].sum() / total_e * 100,
            "Nhánh 2 (Giặt/Tủ lạnh)": df_filtered["Sub_metering_2"].sum() / total_e * 100,
            "Nhánh 3 (Nóng lạnh/ĐH)": df_filtered["Sub_metering_3"].sum() / total_e * 100,
            "Phần chưa tách nhánh": df_filtered["Other_energy_Wh"].sum() / total_e * 100,
        }
        fig3, ax3 = plt.subplots(figsize=(8, 3.0))
        ax3.barh(list(shares.keys()), list(shares.values()),
                 color=["#0284c7", "#10b981", "#f59e0b", "#64748b"])
        for i, v in enumerate(shares.values()):
            ax3.text(v + 0.6, i, f"{v:.2f}%", va="center", fontweight="bold")
        ax3.set_xlim(0, max(shares.values()) + 12)
        ax3.set_xlabel("Tỷ trọng điện năng (%)")
        ax3.set_title("Cơ cấu tiêu thụ điện năng theo nhánh phụ tải")
        ax3.grid(True, axis="x", alpha=0.25)
        st.pyplot(fig3)

# ---------- TAB 3: TÍNH NHANH MẠCH 1 PHA ----------
with tab_calc:
    st.subheader("🧮 Tính toán nhanh thông số điện 1 pha")
    a, b, c, d = st.columns(4)
    p_kw = a.number_input("Công suất P (kW)", min_value=0.01, value=2.2, step=0.1)
    u_v = b.number_input("Điện áp U (V)", min_value=100.0, max_value=300.0, value=220.0, step=1.0)
    cos_phi = c.number_input("Hệ số công suất cosφ", min_value=0.1, max_value=1.0, value=0.9, step=0.01)
    hours = d.number_input("Thời gian sử dụng (giờ)", min_value=0.1, value=3.0, step=0.5)

    s_kva = p_kw / cos_phi
    q_kvar = float(np.sqrt(max(0.0, s_kva**2 - p_kw**2)))
    i_amp = (s_kva * 1000) / u_v
    e_kwh = p_kw * hours
    dev_vn = (u_v - 220) / 220 * 100
    dev_iec = (u_v - 230) / 230 * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Công suất biểu kiến S", f"{s_kva:.3f} kVA")
    m2.metric("Công suất phản kháng Q", f"{q_kvar:.3f} kVAr")
    m3.metric("Dòng điện I", f"{i_amp:.2f} A")
    m4.metric("Điện năng tiêu thụ", f"{e_kwh:.3f} kWh")

    st.info(
        f"**Đối chiếu điện áp {u_v:.1f} V:** "
        f"so với VN (220 V ±5%): **{dev_vn:+.2f}%** "
        f"({'Đạt' if abs(dev_vn) <= 5 else 'Vượt ngưỡng bình thường'}) | "
        f"so với Pháp/IEC (230 V ±10%): **{dev_iec:+.2f}%** "
        f"({'Đạt' if abs(dev_iec) <= 10 else 'Vượt ngưỡng'})."
    )
