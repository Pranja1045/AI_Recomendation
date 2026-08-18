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
            try:
                prod_id = row.get("id")
                disp_name = row.get("productDisplayName", "Unknown Product")
                art_type = row.get("articleType", "")
                col.image(load_image(prod_id), use_container_width=True)
                col.write(disp_name)
                col.caption(art_type)
            except Exception as e:
                col.error("Error loading product")

elif page == "🎯 Recommendations":
    st.title("🎯 Smart Recommendations")
    keyword = st.text_input("Search Product")

    if keyword:
        try:
            matches = search_products(keyword).head(10)
        except Exception as e:
            st.error(f"Search failed: {e}")
            matches = pd.DataFrame()

        cols = st.columns(2)

        for i, (_, row) in enumerate(matches.iterrows()):
            # Use 'with' context managers to keep column layout clean
            with cols[i % 2]:
                try:
                    prod_id = row.get("id")
                    disp_name = row.get("productDisplayName", "Unknown Product")
                    st.image(load_image(prod_id), use_container_width=True)
                    st.write(f"**{disp_name}**")
                    
                    # Save selection to session state and trigger a rerun to draw recommendations
                    if st.button("Select", key=f"select_{prod_id}"):
                        st.session_state.selected_product = prod_id
                        st.rerun()
                except Exception as e:
                    st.error("Error displaying product")

    # Place recommendation display completely outside the search loop block
    if "selected_product" in st.session_state:
        try:
            query, recommendations = recommend_products(st.session_state.selected_product)
            
            st.divider()
            st.subheader("Recommended Products")
            
            rec_cols = st.columns(5)
            for i, (_, row) in enumerate(recommendations.iterrows()):
                with rec_cols[i % 5]:
                    try:
                        prod_id = row.get("id")
                        disp_name = row.get("productDisplayName", "Unknown Product")
                        st.image(load_image(prod_id), use_container_width=True)
                        st.caption(disp_name)
                    except Exception as e:
                        st.caption("Error rendering recommendation")
        except Exception as e:
            st.error(f"Failed to load recommendations: {e}")

elif page == "🗂️ Unique Catalog":
    st.title("🗂️ Unique Product Catalog")
    search = st.text_input("Search Product")

    try:
        filtered = unique_catalog
        if search:
            filtered = unique_catalog[
                unique_catalog["productDisplayName"].str.contains(search, case=False, na=False)
            ]

        cols = st.columns(4)
        for i, (_, row) in enumerate(filtered.head(20).iterrows()):
            with cols[i % 4]:
                try:
                    prod_id = row.get("id")
                    disp_name = row.get("productDisplayName", "Unknown Product")
                    art_type = row.get("articleType", "")
                    st.image(load_image(prod_id), use_container_width=True)
                    st.caption(disp_name)
                    st.caption(art_type)
                except Exception as e:
                    st.caption("Error rendering catalog product")

        st.download_button(
            "📥 Download Unique Catalog",
            unique_catalog.to_csv(index=False),
            "unique_catalog.csv",
            mime="text/csv"
        )
    except Exception as e:
        st.error(f"Catalog view failed: {e}")
