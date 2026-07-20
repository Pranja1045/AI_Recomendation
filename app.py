import streamlit as st
from streamlit_option_menu import option_menu
from utils import *
# --- 1. Sidebar Navigation ---
with st.sidebar:
    page = option_menu(
        menu_title="Navigation",
        options=["🏠 Home", "🔍 Reverse Search", "🎯 Recommendations", "🗂️ Unique Catalog"],
        default_index=0
    )

# --- 2. Page Logic ---
if page == "🏠 Home":
    st.title("🛍️ AI Product Intelligence System")
    st.write(
        """
        This application demonstrates:
        • Reverse Product Search using CLIP
        • Smart Product Recommendation
        • Unique Product Catalog Generation
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Products", len(df))
    col2.metric("Unique Products", len(unique_catalog))
    col3.metric("Duplicates Removed", len(df) - len(unique_catalog))
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: gray; padding: 10px;'>
            💻 AI Product Intelligence System | Developed by <b>Pranjal Sharma</b>
        </div>
        """, 
        unsafe_allow_html=True
    )


elif page == "🔍 Reverse Search":
    st.title("🔍 Reverse Product Search")
    query = st.text_input("Describe a product")

    if st.button("Search"):
        with st.spinner("Searching..."):
            results = reverse_search(query)

        cols = st.columns(5)
        for col, (_, row) in zip(cols, results.iterrows()):
            col.image(load_image(row["id"]), use_container_width=True)
            col.write(row["productDisplayName"])
            col.caption(row["articleType"])

elif page == "🎯 Recommendations":
    st.title("🎯 Smart Recommendations")
    keyword = st.text_input("Search Product")

    if keyword:
        matches = search_products(keyword).head(10)
        cols = st.columns(2)

        for i, (_, row) in enumerate(matches.iterrows()):
            # Use 'with' context managers to keep column layout clean
            with cols[i % 2]:
                st.image(load_image(row["id"]), use_container_width=True)
                st.write(f"**{row['productDisplayName']}**")
                
                # Save selection to session state and trigger a rerun to draw recommendations
                if st.button("Select", key=f"select_{row['id']}"):
                    st.session_state.selected_product = row["id"]
                    st.rerun()

    # Place recommendation display completely outside the search loop block
    if "selected_product" in st.session_state:
        query, recommendations = recommend_products(st.session_state.selected_product)
        
        st.divider()
        st.subheader("Recommended Products")
        
        rec_cols = st.columns(5)
        for i, (_, row) in enumerate(recommendations.iterrows()):
            with rec_cols[i % 5]:
                st.image(load_image(row["id"]), use_container_width=True)
                st.caption(row["productDisplayName"])

elif page == "🗂️ Unique Catalog":
    st.title("🗂️ Unique Product Catalog")
    search = st.text_input("Search Product")

    filtered = unique_catalog
    if search:
        filtered = unique_catalog[
            unique_catalog["productDisplayName"].str.contains(search, case=False, na=False)
        ]

    cols = st.columns(4)
    for i, (_, row) in enumerate(filtered.head(20).iterrows()):
        with cols[i % 4]:
            st.image(load_image(row["id"]), use_container_width=True)
            st.caption(row["productDisplayName"])
            st.caption(row["articleType"])

    st.download_button(
        "📥 Download Unique Catalog",
        unique_catalog.to_csv(index=False),
        "unique_catalog.csv",
        mime="text/csv"
    )
