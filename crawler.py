import asyncio
import uuid
import re
import logging
import pandas as pd
import numpy as np
from datetime import datetime
from bs4 import BeautifulSoup
from playwright.async_api import async_playwright
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =================================================================
# 1. ARCHITECTURAL CONFIGURATION (The Knowledge Base)
# =================================================================
TARGET_COMMODITIES = {
    "Soybean": ["soybean", "सोयाबीन", "soya"],
    "Cotton": ["cotton", "kapas", "कापूस", "कपास", "रूई"],
    "Onion": ["onion", "kanda", "कांदा", "pyaj", "प्याज", "dungri", "ડુંગળી"],
    "Potato": ["potato", "batata", "बटाटा", "alu", "आलू"],
    "Tomato": ["tomato", "tameta", "टमाटर", "टोमॅटो"],
    "Garlic": ["garlic", "lasun", "लहसुन", "लसूण", "lasan"],
    "Wheat": ["wheat", "gehu", "गेहूं", "गहू", "ghau"],
    "Toor Dal": ["toor", "tur", "तूर", "अरहर", "arhar"],
    "Mango": ["mango", "aam", "हापूस", "आंबा", "आम"],
    "Papaya": ["papaya", "papai", "पपई", "पपीता"],
    "Water Melon": ["water melon", "watermelon", "kalingad", "कलिंगड", "तरबूज"],
    "Musk Melon": ["musk melon", "karbuja", "kharbuja", "खरबूज", "करबुजा"]
}

COMM_LIST = list(TARGET_COMMODITIES.keys())
vectorizer = TfidfVectorizer(analyzer='char', ngram_range=(2, 4))
tfidf_matrix = vectorizer.fit_transform(COMM_LIST)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')

# =================================================================
# 2. INTELLIGENT EXTRACTION ENGINE
# =================================================================

class MandiBrain:
    @staticmethod
    def clean_text(text):
        return re.sub(r'\s+', ' ', text).strip()

    @staticmethod
    def extract_arrival(text):
        # Specific patterns for 'Arrival', 'Qty', or Marathi 'आवक'
        patterns = [
            r'(?:Arrival|Qty|Volume|आवक)\s*[:\-\s]*\(?(\d+(?:\.\d+)?)\)?\s*(Tons|MT|Qtl|Bags|Kg|Quintal|Nos)?',
            r'(\d+(?:\.\d+)?)\s*(?:Quintal|MT|Tons|Bags)\s*(?:Arrival|Qty)'
        ]
        for p in patterns:
            m = re.search(p, text, re.I)
            if m:
                return f"{m.group(1)} {m.group(2) if m.group(2) else 'Units'}"
        return "N/A"

    @staticmethod
    def get_prices(text):
        # Filters out dates before looking for prices
        no_date = re.sub(r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}', '', text)
        nums = re.findall(r'\b\d{2,6}\b', no_date)
        prices = sorted([float(n) for n in nums if 10 < float(n) < 250000])
        
        # Unit Logic
        factor = 1.0
        unit = "Quintal"
        if any(x in text.lower() for x in ['/kg', 'per kg', 'किग्र']):
            factor, unit = 100.0, "Kg"
        elif any(x in text.lower() for x in ['ton', ' mt']):
            factor, unit = 0.1, "Ton"
            
        if len(prices) >= 3:
            return [p * factor for p in [prices[0], prices[-1], prices[len(prices)//2]]], unit
        elif prices:
            return [prices[0] * factor] * 3, unit
        return [None, None, None], unit

# =================================================================
# 3. THE RECURSIVE CRAWLER
# =================================================================

async def deep_crawl(context, source_info):
    url, portal_name, default_market = source_info
    page = await context.new_page()
    # Stealth: Randomize User Agent per page
    await page.set_extra_http_headers({"Accept-Language": "en-US,en;q=0.9"})
    
    data_points = []
    try:
        logging.info(f"🌐 Deep Scanning: {portal_name}...")
        await page.goto(url, wait_until="networkidle", timeout=90000)
        
        # Site Specific Triggers (Max Data Capture)
        if "agmarknet" in url:
            await page.select_option("#cphBody_ddlState", label="Maharashtra")
            await page.click("#cphBody_btnSubmit")
            await page.wait_for_selector("#cphBody_gridReport")

        # Scroll to bottom to trigger lazy-loading (Max data capture)
        await page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        await asyncio.sleep(2)

        soup = BeautifulSoup(await page.content(), 'html.parser')
        fallback_date = datetime.now().strftime("%d-%m-%Y")

        # Extraction Strategy: Table Rows + List Items + Divs
        elements = soup.find_all(['tr', 'li', 'div', 'p'])
        
        for el in elements:
            txt = MandiBrain.clean_text(el.get_text(separator=' '))
            if len(txt) < 15: continue
            
            # NLP Match
            query_vec = vectorizer.transform([txt.lower()])
            sim = cosine_similarity(query_vec, tfidf_matrix).flatten()
            idx = np.argmax(sim)
            
            if sim[idx] > 0.4:
                commodity = COMM_LIST[idx]
                prices, unit = MandiBrain.get_prices(txt)
                
                if prices[0]:
                    date_match = re.search(r'\d{1,2}[-/]\d{1,2}[-/]\d{2,4}', txt)
                    entry = {
                        "Commodity": commodity,
                        "Market": default_market,
                        "Arrival_Date": date_match.group(0) if date_match else fallback_date,
                        "Arrival_Qty": MandiBrain.extract_arrival(txt),
                        "Min_Price_Quintal": round(prices[0], 2),
                        "Max_Price_Quintal": round(prices[1], 2),
                        "Modal_Price_Quintal": round(prices[2], 2),
                        "Original_Unit": unit,
                        "Source": portal_name,
                        "Confidence": round(sim[idx], 2),
                        "Extraction_TS": datetime.now().isoformat()
                    }
                    data_points.append(entry)
                    
    except Exception as e:
        logging.error(f"⚠️ Failed {portal_name}: {str(e)}")
    finally:
        await page.close()
    return data_points

# =================================================================
# 4. DATA REFINERY & ORCHESTRATION
# =================================================================

async def main():
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={'width': 1920, 'height': 1080})
        
        sources = [
            ("https://agmarknet.gov.in/DailyMarketReport/StateWiseMarketWiseDailyReport.aspx", "Agmarknet", "Maharashtra-General"),
            ("https://www.mumbaiapmc.org/en/market-price-en/daily-market-price-en", "Mumbai APMC", "Vashi"),
            ("https://www.commodityonline.com/mandiprices/market/vashi-new-mumbai", "CommodityOnline", "Vashi"),
            ("https://www.commodityonline.com/mandiprices/market/mumbai-onion-potato-market", "CommodityOnline", "Mumbai-Onion-Potato"),
            ("https://www.commodityonline.com/mandiprices/market/mumbai-fruit-market", "CommodityOnline", "Mumbai-Fruit"),
            ("https://www.commodityonline.com/mandiprices/market/vasai", "CommodityOnline", "Vasai"),
            ("https://www.commoditymarketlive.com/mandi-price-market/kalyan-apmc", "CommodityMarketLive", "Kalyan")
        ]

        results = await asyncio.gather(*[deep_crawl(context, s) for s in sources])
        flat_results = [item for sublist in results for item in sublist]

        if flat_results:
            df = pd.DataFrame(flat_results)
            
            # --- THE DATA MAXIMIZER FILTER ---
            # 1. Deduplication (Keep the one with highest Confidence Score)
            df = df.sort_values('Confidence', ascending=False).drop_duplicates(
                subset=['Commodity', 'Market', 'Arrival_Date', 'Modal_Price_Quintal']
            )
            
            # 2. Outlier Removal (Ensures quality despite maximum quantity)
            iso = IsolationForest(contamination=0.05)
            df['is_valid'] = iso.fit_predict(df[['Modal_Price_Quintal']])
            df = df[df['is_valid'] == 1].drop(columns=['is_valid'])

            output_file = f"Max_Mandi_Data_{datetime.now().strftime('%Y%m%d_%H%M')}.csv"
            df.to_csv(output_file, index=False)
            print(f"\n📊 TOTAL UNIQUE RECORDS CAPTURED: {len(df)}")
            print(f"📁 SAVED TO: {output_file}")
        else:
            print("❌ No data captured. Check internet connection or site accessibility.")

        await browser.close()

if __name__ == "__main__":
    asyncio.run(main())