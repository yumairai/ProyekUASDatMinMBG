"""
Aplikasi Analisis Sentimen Berita
Streamlit Web Application
"""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import json
import re
from pathlib import Path

# Import inference functions
from inference_pipeline import analyze_new_text

# ================================================================
# PAGE CONFIG
# ================================================================
st.set_page_config(
    page_title="Analisis Sentimen Berita",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================================================================
# CUSTOM CSS
# ================================================================
st.markdown("""
<style>
    /* Main styling */
    .main {
        padding: 0rem 1rem;
    }
    
    /* Card styling */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin: 10px 0;
    }
    
    .metric-card h3 {
        margin: 0;
        font-size: 1.2em;
        font-weight: 600;
    }
    
    .metric-card p {
        margin: 5px 0 0 0;
        font-size: 2em;
        font-weight: 700;
    }
    
    /* Sentiment badges */
    .sentiment-positive {
        background-color: #10b981;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    
    .sentiment-negative {
        background-color: #ef4444;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    
    .sentiment-neutral {
        background-color: #6b7280;
        color: white;
        padding: 8px 16px;
        border-radius: 20px;
        font-weight: 600;
        display: inline-block;
    }
    
    /* Result box */
    .result-box {
        background-color: #f8fafc;
        border-left: 4px solid #3b82f6;
        padding: 20px;
        border-radius: 8px;
        margin: 20px 0;
    }
    
    /* Stats container */
    .stats-container {
        display: flex;
        gap: 20px;
        margin: 20px 0;
    }
    
    /* Button styling */
    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        border: none;
        padding: 12px 24px;
        border-radius: 8px;
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
    }
    
    /* Sidebar styling */
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8fafc 0%, #e5e7eb 100%);
    }
    
    /* Info box */
    .info-box {
        background-color: #dbeafe;
        border-left: 4px solid #3b82f6;
        padding: 15px;
        border-radius: 8px;
        margin: 15px 0;
    }
    
    .warning-box {
        background-color: #fef3c7;
        border-left: 4px solid #f59e0b;
        padding: 15px;
        border-radius: 8px;
        margin: 15px 0;
    }
    
    .success-box {
        background-color: #d1fae5;
        border-left: 4px solid #10b981;
        padding: 15px;
        border-radius: 8px;
        margin: 15px 0;
    }
</style>
""", unsafe_allow_html=True)

# ================================================================
# SESSION STATE INITIALIZATION
# ================================================================
if 'analysis_history' not in st.session_state:
    st.session_state.analysis_history = []

if 'statistics' not in st.session_state:
    st.session_state.statistics = {
        'positive': 0,
        'negative': 0,
        'neutral': 0,
        'total': 0
    }

# ================================================================
# HELPER FUNCTIONS
# ================================================================

def get_sentiment_color(sentiment):
    """Return color based on sentiment"""
    colors = {
        'positive': '#10b981',
        'negative': '#ef4444',
        'neutral': '#6b7280'
    }
    return colors.get(sentiment.lower(), '#6b7280')

def get_sentiment_emoji(sentiment):
    """Return emoji based on sentiment"""
    emojis = {
        'positive': '😊',
        'negative': '😟',
        'neutral': '😐'
    }
    return emojis.get(sentiment.lower(), '🤔')

def create_gauge_chart(confidence, sentiment):
    """Create confidence gauge chart"""
    color = get_sentiment_color(sentiment)
    
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = confidence,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Confidence Score", 'font': {'size': 20}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 50], 'color': '#fee2e2'},
                {'range': [50, 75], 'color': '#fef3c7'},
                {'range': [75, 100], 'color': '#d1fae5'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 80
            }
        }
    ))
    
    fig.update_layout(
        height=250,
        margin=dict(l=20, r=20, t=50, b=20)
    )
    
    return fig

def create_sentiment_distribution_chart(stats):
    """Create sentiment distribution pie chart"""
    labels = ['Positive', 'Neutral', 'Negative']
    values = [stats['positive'], stats['neutral'], stats['negative']]
    colors = ['#10b981', '#6b7280', '#ef4444']
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=.4,
        marker_colors=colors,
        textinfo='label+percent',
        textfont_size=14
    )])
    
    fig.update_layout(
        title_text="Distribusi Sentimen",
        height=300,
        margin=dict(l=20, r=20, t=50, b=20),
        showlegend=True
    )
    
    return fig

def save_analysis_to_history(result, text_preview):
    """Save analysis result to session history"""
    st.session_state.analysis_history.append({
        'timestamp': datetime.now(),
        'text_preview': text_preview[:100],
        'sentiment': result['sentiment'],
        'confidence': result['confidence_percent'],
        'predicted_effect': result['predicted_effect'],
        'framing': result['framing']
    })
    
    # Update statistics
    st.session_state.statistics[result['sentiment']] += 1
    st.session_state.statistics['total'] += 1

def export_history_to_csv():
    """Export analysis history to CSV"""
    if not st.session_state.analysis_history:
        return None
    
    df = pd.DataFrame(st.session_state.analysis_history)
    return df.to_csv(index=False).encode('utf-8')

# ================================================================
# SIDEBAR
# ================================================================
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/news.png", width=80)
    st.title("📰 Sentiment Analyzer")
    st.markdown("---")
    
    # Mode selection
    st.subheader("🎯 Mode Analisis")
    analysis_mode = st.radio(
        "Pilih mode:",
        ["Single Text", "Batch Analysis", "Compare Texts"],
        help="Pilih mode analisis yang sesuai dengan kebutuhan Anda"
    )
    
    st.markdown("---")
    
    # Statistics
    st.subheader("📊 Session Statistics")
    stats = st.session_state.statistics
    
    if stats['total'] > 0:
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Total", stats['total'])
            st.metric("Positive", stats['positive'])
        with col2:
            st.metric("Neutral", stats['neutral'])
            st.metric("Negative", stats['negative'])
        
        # Mini chart
        if stats['total'] > 0:
            st.plotly_chart(
                create_sentiment_distribution_chart(stats),
                use_container_width=True,
                config={'displayModeBar': False}
            )
    else:
        st.info("Belum ada data analisis")
    
    st.markdown("---")
    
    # Export section
    st.subheader("💾 Export Data")
    if st.session_state.analysis_history:
        csv_data = export_history_to_csv()
        st.download_button(
            label="📥 Download History CSV",
            data=csv_data,
            file_name=f"sentiment_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv"
        )
        
        if st.button("🗑️ Clear History"):
            st.session_state.analysis_history = []
            st.session_state.statistics = {
                'positive': 0,
                'negative': 0,
                'neutral': 0,
                'total': 0
            }
            st.success("History cleared!")
            st.rerun()
    else:
        st.info("Belum ada history untuk di-export")
    
    st.markdown("---")
    st.caption("© 2024 Sentiment Analyzer v1.0")

# ================================================================
# MAIN CONTENT
# ================================================================

# Header
st.title("🎯 Analisis Sentimen Berita")
st.markdown("""
<div class="info-box">
    <b>📌 Tentang Aplikasi:</b><br>
    Sistem analisis sentimen berita berbasis AI yang mendeteksi sentimen (positif/negatif/netral), 
    predicted effect, dan frame/topik berita secara otomatis.
</div>
""", unsafe_allow_html=True)

# ================================================================
# MODE 1: SINGLE TEXT ANALYSIS
# ================================================================
if analysis_mode == "Single Text":
    st.header("📝 Analisis Single Text")
    
    # Input section
    col1, col2 = st.columns([3, 1])
    
    with col1:
        text_input = st.text_area(
            "Masukkan teks berita:",
            height=200,
            placeholder="Paste teks berita Anda di sini... (minimal 20 karakter)",
            help="Teks minimal 20 karakter untuk analisis yang akurat"
        )
    
    with col2:
        st.markdown("### 📋 Quick Tips")
        st.markdown("""
        - Min 20 karakter
        - Max optimal 500 kata
        - Teks berita lengkap
        - Bahasa Indonesia
        """)
        
        if text_input:
            word_count = len(text_input.split())
            char_count = len(text_input)
            st.metric("Jumlah Kata", word_count)
            st.metric("Jumlah Karakter", char_count)
    
    # Analyze button
    if st.button("🚀 Analisis Sekarang", type="primary", use_container_width=True):
        if len(text_input.strip()) < 20:
            st.error("❌ Teks terlalu pendek! Minimal 20 karakter.")
        else:
            with st.spinner("🔄 Menganalisis teks..."):
                try:
                    # Perform analysis
                    result = analyze_new_text(text_input)
                    
                    # Save to history
                    save_analysis_to_history(result, text_input)
                    
                    # Display results
                    st.success("✅ Analisis berhasil!")
                    
                    # Main result card
                    sentiment = result['sentiment']
                    emoji = get_sentiment_emoji(sentiment)
                    
                    st.markdown(f"""
                    <div class="result-box">
                        <h2>{emoji} Sentimen: <span class="sentiment-{sentiment}">{sentiment.upper()}</span></h2>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Metrics in columns
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric(
                            "Confidence",
                            f"{result['confidence_percent']}%",
                            help="Tingkat keyakinan model"
                        )
                    
                    with col2:
                        st.metric(
                            "Level",
                            result['confidence_level'].title(),
                            help="Intensitas sentimen"
                        )
                    
                    with col3:
                        st.metric(
                            "Predicted Effect",
                            result['predicted_effect'].replace('_', ' ').title(),
                            help="Dampak prediksi berita"
                        )
                    
                    with col4:
                        st.metric(
                            "Framing",
                            result['framing'].title(),
                            help="Topik/kategori berita"
                        )
                    
                    # Detailed analysis tabs
                    tab1, tab2, tab3, tab4 = st.tabs([
                        "📊 Detail Analisis",
                        "🎯 Interpretasi",
                        "📰 Validasi Berita",
                        "📈 Visualisasi"
                    ])
                    
                    with tab1:
                        st.markdown("### 📊 Hasil Analisis Lengkap")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.markdown("**Sentiment Analysis:**")
                            st.write(f"• Sentimen: **{result['sentiment'].upper()}**")
                            st.write(f"• Confidence: **{result['confidence_percent']}%**")
                            st.write(f"• Level: **{result['confidence_level'].title()}**")
                            
                            st.markdown("**Predicted Effect:**")
                            st.write(f"• Effect: **{result['predicted_effect'].replace('_', ' ').title()}**")
                            st.write(f"• Deskripsi: {result['effect_description']}")
                        
                        with col2:
                            st.markdown("**Konteks Berita:**")
                            st.write(f"• Frame/Topik: **{result['framing'].title()}**")
                            st.write(f"• Panjang Teks: **{result['text_length_words']} kata**")
                            
                            validation = result['news_validation']
                            st.markdown("**Validasi Kelayakan:**")
                            status = "✅ Layak" if validation['is_news_worthy'] else "❌ Perlu Revisi"
                            st.write(f"• Status: {status}")
                            st.write(f"• Rekomendasi: {validation['recommendation']}")
                    
                    with tab2:
                        st.markdown("### 💡 Interpretasi Hasil")
                        st.info(result['interpretation'])
                        
                        st.markdown("### 🎭 Penjelasan Predicted Effect")
                        st.write(result['effect_description'])
                        
                        validation = result['news_validation']
                        if not validation['is_news_worthy']:
                            st.markdown("### ⚠️ Catatan Validasi")
                            for issue in validation['issues']:
                                st.warning(f"• {issue}")
                    
                    with tab3:
                        st.markdown("### 📰 Validasi Kelayakan Berita")
                        
                        validation = result['news_validation']
                        
                        if validation['is_news_worthy']:
                            st.markdown("""
                            <div class="success-box">
                                <h4>✅ Berita Layak Publikasi</h4>
                                <p>Teks berita memenuhi standar kelayakan untuk dipublikasikan.</p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            st.markdown("""
                            <div class="warning-box">
                                <h4>⚠️ Berita Perlu Revisi</h4>
                                <p>Teks berita perlu perbaikan sebelum publikasi.</p>
                            </div>
                            """, unsafe_allow_html=True)
                        
                        st.markdown("**📋 Detail Validasi:**")
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            st.write(f"**Status:** {validation['recommendation']}")
                            st.write(f"**Panjang Teks:** {result['text_length_words']} kata")
                        
                        with col2:
                            st.write("**Catatan:**")
                            for issue in validation['issues']:
                                st.write(f"• {issue}")
                    
                    with tab4:
                        st.markdown("### 📈 Visualisasi Data")
                        
                        col1, col2 = st.columns(2)
                        
                        with col1:
                            # Confidence gauge
                            fig_gauge = create_gauge_chart(
                                result['confidence_percent'],
                                result['sentiment']
                            )
                            st.plotly_chart(fig_gauge, use_container_width=True)
                        
                        with col2:
                            # Sentiment breakdown
                            st.markdown("**Sentiment Breakdown:**")
                            
                            sentiment_data = {
                                'Metric': ['Confidence', 'Word Count'],
                                'Value': [result['confidence_percent'], result['text_length_words']]
                            }
                            
                            fig_bar = px.bar(
                                sentiment_data,
                                x='Metric',
                                y='Value',
                                color='Metric',
                                title='Key Metrics'
                            )
                            st.plotly_chart(fig_bar, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"❌ Error saat analisis: {str(e)}")
                    st.exception(e)

# ================================================================
# MODE 2: BATCH ANALYSIS
# ================================================================
elif analysis_mode == "Batch Analysis":
    st.header("📦 Batch Analysis")
    
    st.markdown("""
    <div class="info-box">
        <b>📌 Cara Penggunaan Batch Analysis:</b><br>
        1. Upload file CSV dengan kolom 'text' atau 'isi_berita'<br>
        2. Atau masukkan teks manual (satu per baris)<br>
        3. Klik tombol "Analisis Batch" untuk memproses semua teks
    </div>
    """, unsafe_allow_html=True)
    
    # Input method selection
    input_method = st.radio(
        "Pilih metode input:",
        ["Upload CSV", "Input Manual"]
    )
    
    texts_to_analyze = []
    
    if input_method == "Upload CSV":
        uploaded_file = st.file_uploader(
            "Upload file CSV",
            type=['csv'],
            help="File harus memiliki kolom 'text' atau 'isi_berita'"
        )
        
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"✅ File berhasil diupload! Total: {len(df)} rows")
                
                # Find text column
                text_col = None
                for col in ['text', 'isi_berita', 'Text', 'Isi_Berita']:
                    if col in df.columns:
                        text_col = col
                        break
                
                if text_col:
                    st.info(f"📋 Kolom teks terdeteksi: **{text_col}**")
                    st.dataframe(df.head(), use_container_width=True)
                    
                    texts_to_analyze = df[text_col].dropna().tolist()
                    st.write(f"**Total teks valid:** {len(texts_to_analyze)}")
                else:
                    st.error("❌ Kolom 'text' atau 'isi_berita' tidak ditemukan!")
            
            except Exception as e:
                st.error(f"❌ Error membaca file: {str(e)}")
    
    else:  # Input Manual
        manual_input = st.text_area(
            "Masukkan teks (satu per baris):",
            height=300,
            placeholder="Teks 1\nTeks 2\nTeks 3\n...",
            help="Pisahkan setiap teks dengan enter/new line"
        )
        
        if manual_input:
            texts_to_analyze = [
                text.strip() for text in manual_input.split('\n')
                if len(text.strip()) >= 20
            ]
            st.info(f"📊 Total teks valid: **{len(texts_to_analyze)}**")
    
    # Analyze button
    if texts_to_analyze and st.button("🚀 Analisis Batch", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        results = []
        
        for i, text in enumerate(texts_to_analyze):
            try:
                status_text.text(f"Processing {i+1}/{len(texts_to_analyze)}...")
                result = analyze_new_text(text)
                
                results.append({
                    'ID': i+1,
                    'Text Preview': text[:100] + '...' if len(text) > 100 else text,
                    'Sentiment': result['sentiment'],
                    'Confidence (%)': result['confidence_percent'],
                    'Level': result['confidence_level'],
                    'Predicted Effect': result['predicted_effect'],
                    'Framing': result['framing'],
                    'News Worthy': '✅' if result['news_validation']['is_news_worthy'] else '❌'
                })
                
                # Update session stats
                st.session_state.statistics[result['sentiment']] += 1
                st.session_state.statistics['total'] += 1
                
                progress_bar.progress((i + 1) / len(texts_to_analyze))
            
            except Exception as e:
                st.warning(f"⚠️ Error on text {i+1}: {str(e)}")
                continue
        
        status_text.text("✅ Analisis selesai!")
        
        # Display results
        st.success(f"✅ Berhasil menganalisis {len(results)} teks!")
        
        # Summary statistics
        st.markdown("### 📊 Summary Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        
        sentiment_counts = pd.DataFrame(results)['Sentiment'].value_counts()
        
        with col1:
            st.metric("Total Analyzed", len(results))
        with col2:
            st.metric("Positive", sentiment_counts.get('positive', 0))
        with col3:
            st.metric("Neutral", sentiment_counts.get('neutral', 0))
        with col4:
            st.metric("Negative", sentiment_counts.get('negative', 0))
        
        # Results table
        st.markdown("### 📋 Detail Hasil")
        df_results = pd.DataFrame(results)
        st.dataframe(df_results, use_container_width=True, height=400)
        
        # Visualizations
        st.markdown("### 📈 Visualisasi")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Sentiment distribution
            fig_pie = px.pie(
                df_results,
                names='Sentiment',
                title='Distribusi Sentimen',
                color='Sentiment',
                color_discrete_map={
                    'positive': '#10b981',
                    'neutral': '#6b7280',
                    'negative': '#ef4444'
                }
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col2:
            # Confidence distribution
            fig_hist = px.histogram(
                df_results,
                x='Confidence (%)',
                title='Distribusi Confidence Score',
                nbins=20,
                color_discrete_sequence=['#667eea']
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        
        # Export results
        st.markdown("### 💾 Export Hasil")
        csv = df_results.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Hasil CSV",
            data=csv,
            file_name=f"batch_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

# ================================================================
# MODE 3: COMPARE TEXTS
# ================================================================
else:  # Compare Texts
    st.header("🔄 Compare Texts")
    
    st.markdown("""
    <div class="info-box">
        <b>📌 Cara Penggunaan Compare Mode:</b><br>
        Masukkan dua teks berita yang ingin dibandingkan, lalu klik tombol "Bandingkan" 
        untuk melihat perbedaan sentimen, confidence, dan karakteristik lainnya.
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 📝 Teks 1")
        text1 = st.text_area(
            "Masukkan teks berita pertama:",
            height=200,
            key="text1",
            placeholder="Paste teks berita pertama di sini..."
        )
        if text1:
            st.caption(f"Jumlah kata: {len(text1.split())} | Karakter: {len(text1)}")
    
    with col2:
        st.markdown("### 📝 Teks 2")
        text2 = st.text_area(
            "Masukkan teks berita kedua:",
            height=200,
            key="text2",
            placeholder="Paste teks berita kedua di sini..."
        )
        if text2:
            st.caption(f"Jumlah kata: {len(text2.split())} | Karakter: {len(text2)}")
    
    if st.button("🔄 Bandingkan Sekarang", type="primary", use_container_width=True):
        if len(text1.strip()) < 20 or len(text2.strip()) < 20:
            st.error("❌ Kedua teks harus minimal 20 karakter!")
        else:
            with st.spinner("🔄 Membandingkan teks..."):
                try:
                    # Analyze both texts
                    result1 = analyze_new_text(text1)
                    result2 = analyze_new_text(text2)
                    
                    # Save to history
                    save_analysis_to_history(result1, text1)
                    save_analysis_to_history(result2, text2)
                    
                    st.success("✅ Perbandingan berhasil!")
                    
                    # Comparison header
                    st.markdown("### 🎯 Hasil Perbandingan")
                    
                    # Side by side comparison
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("#### 📄 Teks 1")
                        emoji1 = get_sentiment_emoji(result1['sentiment'])
                        st.markdown(f"""
                        <div class="result-box" style="border-left-color: {get_sentiment_color(result1['sentiment'])}">
                            <h3>{emoji1} {result1['sentiment'].upper()}</h3>
                            <p>Confidence: <b>{result1['confidence_percent']}%</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        st.metric("Level", result1['confidence_level'].title())
                        st.metric("Predicted Effect", result1['predicted_effect'].replace('_', ' ').title())
                        st.metric("Framing", result1['framing'].title())
                        st.metric("Word Count", result1['text_length_words'])
                    
                    with col2:
                        st.markdown("#### 📄 Teks 2")
                        emoji2 = get_sentiment_emoji(result2['sentiment'])
                        st.markdown(f"""
                        <div class="result-box" style="border-left-color: {get_sentiment_color(result2['sentiment'])}">
                            <h3>{emoji2} {result2['sentiment'].upper()}</h3>
                            <p>Confidence: <b>{result2['confidence_percent']}%</b></p>
                        </div>
                        """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"❌ Terjadi error saat membandingkan teks: {e}")