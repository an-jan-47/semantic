import time
from typing import Any, Dict, List, Tuple

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer, CrossEncoder

app = FastAPI(title="Offline Semantic Search with Re-ranking", version="1.0")

# ----------------------------
# 77 documents (same as before)
# ----------------------------
docs: List[Dict[str, Any]] = [
    {"id": 0, "content": "India's economy grows 7.2% in Q4 2025 amid strong manufacturing and IT exports. RBI maintains repo rate at 6.5%.", "metadata": {"source": "Economic Times", "date": "2026-02-10"}},
    {"id": 1, "content": "Climate change: UN warns of 2.5°C warming by 2030 unless emissions cut 45% immediately. India commits to net-zero by 2070.", "metadata": {"source": "BBC News", "date": "2026-02-12"}},
    {"id": 2, "content": "Delhi AQI hits 450, worst in 5 years. GRAP Stage 4 imposed, schools shut, construction banned.", "metadata": {"source": "Hindustan Times", "date": "2026-02-14"}},
    {"id": 3, "content": "US President Donald Trump signs an executive order pausing parts of federal AI regulation. Tech shares rise on expectations of lighter compliance costs.", "metadata": {"source": "Reuters", "date": "2026-02-13"}},
    {"id": 4, "content": "ISRO launches a NavIC satellite to improve regional positioning accuracy for transport and disaster response services across India.", "metadata": {"source": "The Hindu", "date": "2026-02-11"}},
    {"id": 5, "content": "Bitcoin rises above $100,000 as US regulators approve additional spot crypto ETFs and institutional inflows increase.", "metadata": {"source": "CoinDesk", "date": "2026-02-09"}},
    {"id": 6, "content": "Health officials monitor a new COVID-19 sub-variant after clusters appear in several states. Doctors advise boosters for high-risk groups.", "metadata": {"source": "Times of India", "date": "2026-02-08"}},
    {"id": 7, "content": "India win a Test match after a double century anchors a record chase. Bowlers take 18 wickets across four days.", "metadata": {"source": "Cricbuzz", "date": "2026-02-07"}},
    {"id": 8, "content": "India’s Budget 2026 increases green energy allocation and announces incentives for solar manufacturing and grid storage projects.", "metadata": {"source": "Financial Express", "date": "2026-02-01"}},
    {"id": 9, "content": "A major AI company releases an upgraded multimodal model that improves reasoning and image understanding, intensifying competition in enterprise AI tools.", "metadata": {"source": "TechCrunch", "date": "2026-02-05"}},
    {"id": 10, "content": "China’s growth slows as exports weaken. Policymakers signal new measures to boost domestic consumption and property market confidence.", "metadata": {"source": "SCMP", "date": "2026-02-04"}},
    {"id": 11, "content": "Delhi Metro approves a new expansion phase to add 100 km of lines, aiming to reduce road congestion and commute times.", "metadata": {"source": "Indian Express", "date": "2026-02-03"}},
    {"id": 12, "content": "An EV maker unveils a lower-cost model and outlines plans for entering the Indian market after expanding charging partnerships.", "metadata": {"source": "Electrek", "date": "2026-02-02"}},
    {"id": 13, "content": "WHO says a recent mpox surge has stabilized, but urges continued surveillance and vaccination for vulnerable populations.", "metadata": {"source": "WHO", "date": "2026-01-30"}},
    {"id": 14, "content": "IPL auction highlights include a record bid for a star batter and big spending by multiple franchises to strengthen bowling lineups.", "metadata": {"source": "ESPN Cricinfo", "date": "2026-01-28"}},
    {"id": 15, "content": "GPU shortages tighten as demand for AI training increases. Startups report longer wait times and higher cloud compute prices.", "metadata": {"source": "Ars Technica", "date": "2026-01-27"}},
    {"id": 16, "content": "At the G20, India pushes for climate finance for developing nations and highlights adaptation needs for heatwaves and floods.", "metadata": {"source": "NDTV", "date": "2026-01-25"}},
    {"id": 17, "content": "Indian stock markets rally to new highs led by banking and IT. Analysts cite earnings upgrades and steady domestic inflows.", "metadata": {"source": "Moneycontrol", "date": "2026-01-24"}},
    {"id": 18, "content": "New satellite observations show declining Arctic sea ice extent, raising concerns for global weather patterns and sea-level risks.", "metadata": {"source": "NASA", "date": "2026-01-23"}},
    {"id": 19, "content": "A global tech company announces layoffs and restructuring as it shifts investment toward generative AI products and data centers.", "metadata": {"source": "Bloomberg", "date": "2026-01-22"}},
    {"id": 20, "content": "Ayodhya sees a surge in tourism with new infrastructure projects and increased rail connectivity to manage large visitor inflows.", "metadata": {"source": "ANI", "date": "2026-01-21"}},
    {"id": 21, "content": "Researchers report progress in quantum computing stability, suggesting improved error correction and longer coherent operation times.", "metadata": {"source": "MIT Tech Review", "date": "2026-01-20"}},
    {"id": 22, "content": "Floods in Pakistan displace large populations as river embankments fail. Relief agencies seek emergency funding for shelter and clean water.", "metadata": {"source": "Dawn", "date": "2026-01-19"}},
    {"id": 23, "content": "India approves new semiconductor investments including packaging and fabrication, aiming to reduce import dependence for chips.", "metadata": {"source": "PIB", "date": "2026-01-18"}},
    {"id": 24, "content": "A private space company details next steps for heavy-lift rocket upgrades and discusses potential collaborations for lunar missions.", "metadata": {"source": "Space industry", "date": "2026-01-17"}},
    {"id": 25, "content": "UPI transaction volumes reach a new monthly record as digital payments expand to smaller towns and offline merchants.", "metadata": {"source": "NPCI", "date": "2026-01-16"}},
    {"id": 26, "content": "International climate talks stall over finance commitments and timelines, with negotiators extending meetings to avoid a collapse.", "metadata": {"source": "Guardian", "date": "2026-01-15"}},
    {"id": 27, "content": "Telecom firms report successful next-gen network trials, highlighting faster throughput and lower latency for industrial use cases.", "metadata": {"source": "Business Standard", "date": "2026-01-14"}},
    {"id": 28, "content": "A development bank trims India growth forecasts citing uneven monsoon rains and global demand uncertainty, while keeping outlook positive.", "metadata": {"source": "World Bank", "date": "2026-01-13"}},
    {"id": 29, "content": "A brain-computer interface demo shows improved decoding of intended speech in a clinical trial, raising hopes for assistive communication.", "metadata": {"source": "Science desk", "date": "2026-01-12"}},
    {"id": 30, "content": "Severe flooding disrupts transport and power in parts of Kerala. Authorities focus on evacuation and restoring critical services.", "metadata": {"source": "India Today", "date": "2026-01-11"}},
    {"id": 31, "content": "A major electronics brand launches a second-generation mixed-reality headset with better displays and lighter hardware.", "metadata": {"source": "Gadgets", "date": "2026-01-10"}},
    {"id": 32, "content": "State election results reshape regional alliances as parties negotiate coalition terms and policy priorities for the next year.", "metadata": {"source": "Election desk", "date": "2026-01-09"}},
    {"id": 33, "content": "A large cloud provider outage affects multiple apps for several hours. Engineers cite network routing issues and roll back changes.", "metadata": {"source": "Cloud status", "date": "2026-01-08"}},
    {"id": 34, "content": "India crosses a major solar capacity milestone, supported by falling panel costs and new transmission corridors for renewable power.", "metadata": {"source": "MNRE", "date": "2026-01-07"}},
    {"id": 35, "content": "A research lab releases a new protein-structure tool that helps predict interactions and may speed up drug discovery pipelines.", "metadata": {"source": "Nature", "date": "2026-01-06"}},
    {"id": 36, "content": "The rupee weakens against the dollar as oil prices rise and foreign investors reduce exposure to emerging markets.", "metadata": {"source": "RBI", "date": "2026-01-05"}},
    {"id": 37, "content": "A Grand Slam final features a five-set thriller as the champion defends the title with strong serving and baseline play.", "metadata": {"source": "ATP", "date": "2026-01-04"}},
    {"id": 38, "content": "A major infrastructure group wins an airport development contract covering multiple cities, promising upgrades in capacity and passenger experience.", "metadata": {"source": "AAI", "date": "2026-01-03"}},
    {"id": 39, "content": "New carbon border measures increase costs for steel exports. Industry groups ask for transition time and cleaner production support.", "metadata": {"source": "EU policy", "date": "2026-01-02"}},
    {"id": 40, "content": "A fast-growing electric mobility company files for an IPO after strong sales. Analysts focus on margins and battery supply contracts.", "metadata": {"source": "Markets", "date": "2025-12-31"}},
    {"id": 41, "content": "Scientists warn that permafrost thaw could release more greenhouse gases, reinforcing warming feedback loops.", "metadata": {"source": "NOAA", "date": "2025-12-30"}},
    {"id": 42, "content": "An edtech firm announces restructuring and cost-cutting as it shifts focus toward profitable test prep and tutoring operations.", "metadata": {"source": "Startup desk", "date": "2025-12-29"}},
    {"id": 43, "content": "A space telescope survey identifies several candidate exoplanets in habitable zones, prompting follow-up observations for atmospheres.", "metadata": {"source": "NASA", "date": "2025-12-28"}},
    {"id": 44, "content": "India’s electric vehicle sales accelerate as more models launch and state subsidies expand charging infrastructure in urban areas.", "metadata": {"source": "Auto desk", "date": "2025-12-27"}},
    {"id": 45, "content": "A summit of emerging economies discusses trade settlement mechanisms and proposals to reduce dependence on a single reserve currency.", "metadata": {"source": "International", "date": "2025-12-26"}},
    {"id": 46, "content": "Generative AI tools see record daily usage. Companies invest in safety, enterprise controls, and cheaper inference infrastructure.", "metadata": {"source": "Tech", "date": "2025-12-25"}},
    {"id": 47, "content": "Mumbai local rail upgrades accelerate electrification and station renovations aimed at improving frequency and safety.", "metadata": {"source": "Railways", "date": "2025-12-24"}},
    {"id": 48, "content": "A global report warns hunger is rising in conflict-affected regions. Aid groups push for resilient agriculture and supply chains.", "metadata": {"source": "FAO", "date": "2025-12-23"}},
    {"id": 49, "content": "A payments bank faces regulatory restrictions after compliance findings. Customers are advised to follow official transfer instructions.", "metadata": {"source": "RBI", "date": "2025-12-22"}},
    {"id": 50, "content": "IIT researchers publish results on advanced materials that could improve energy storage. Peer review focuses on reproducibility and scale.", "metadata": {"source": "IIT", "date": "2025-12-21"}},
    {"id": 51, "content": "Himalayan glaciers retreat faster, raising long-term concerns for water availability and hydropower planning across river basins.", "metadata": {"source": "ICIMOD", "date": "2025-12-20"}},
    {"id": 52, "content": "IT sector earnings beat expectations as deal pipelines recover. Firms highlight AI services and cloud migration demand.", "metadata": {"source": "NSE", "date": "2025-12-19"}},
    {"id": 53, "content": "A reusable rocket test achieves a milestone recovery, supporting future cost reductions for satellite launches.", "metadata": {"source": "Space", "date": "2025-12-18"}},
    {"id": 54, "content": "India’s forest cover shows modest gains in a new report, though experts caution about biodiversity quality and fragmentation.", "metadata": {"source": "Forest Report", "date": "2025-12-17"}},
    {"id": 55, "content": "An open-source AI model release sparks debate on performance versus safety controls, with developers praising easier deployment.", "metadata": {"source": "AI community", "date": "2025-12-16"}},
    {"id": 56, "content": "Bengaluru faces water stress as reservoir levels dip. Authorities recommend conservation and review industrial consumption.", "metadata": {"source": "City desk", "date": "2025-12-15"}},
    {"id": 57, "content": "Global sea levels continue to rise with warming oceans and melting ice. Coastal planning efforts focus on resilience and adaptation.", "metadata": {"source": "IPCC", "date": "2025-12-14"}},
    {"id": 58, "content": "A food delivery company expands quick-commerce operations, acquiring a rival to strengthen last-mile logistics and dark store coverage.", "metadata": {"source": "Business", "date": "2025-12-13"}},
    {"id": 59, "content": "A physics lab reports signals consistent with a new particle candidate, with independent verification planned using additional datasets.", "metadata": {"source": "CERN", "date": "2025-12-12"}},
    {"id": 60, "content": "A farmer income-support scheme reaches new beneficiaries, with officials highlighting direct transfers and verification improvements.", "metadata": {"source": "PIB", "date": "2025-12-11"}},
    {"id": 61, "content": "A subscription service crosses a new global membership milestone, with India among the fastest-growing markets for streaming content.", "metadata": {"source": "Company", "date": "2025-12-10"}},
    {"id": 62, "content": "Meteorologists forecast near-normal monsoon conditions as ocean patterns shift, though regional distribution remains uncertain.", "metadata": {"source": "IMD", "date": "2025-12-09"}},
    {"id": 63, "content": "India’s startup ecosystem adds new unicorns as fintech and SaaS attract investment, while investors scrutinize unit economics.", "metadata": {"source": "Report", "date": "2025-12-08"}},
    {"id": 64, "content": "A vaccine receives wider international approval, supporting export shipments and booster campaigns in several countries.", "metadata": {"source": "WHO", "date": "2025-12-07"}},
    {"id": 65, "content": "A central bank expands the digital currency pilot, adding more banks and merchants for controlled testing of retail payments.", "metadata": {"source": "RBI", "date": "2025-12-06"}},
    {"id": 66, "content": "A glacial lake outburst flood risk prompts evacuation drills near trekking routes. Authorities plan monitoring and early warning systems.", "metadata": {"source": "Disaster desk", "date": "2025-12-05"}},
    {"id": 67, "content": "A chip equipment supplier ships next-generation lithography tools, intensifying competition among foundries seeking advanced nodes.", "metadata": {"source": "Semicon", "date": "2025-12-04"}},
    {"id": 68, "content": "Electronics manufacturing in India rises as supply chains shift. New facilities aim to improve component localization and exports.", "metadata": {"source": "Manufacturing", "date": "2025-12-03"}},
    {"id": 69, "content": "A global report warns plastic production continues rising while recycling remains low, urging policy action on packaging and waste.", "metadata": {"source": "OECD", "date": "2025-12-02"}},
    {"id": 70, "content": "A major ticketing app experiences heavy-load issues during Tatkal booking hours. Engineers add capacity and improve queueing.", "metadata": {"source": "IRCTC", "date": "2025-12-01"}},
    {"id": 71, "content": "India approves a lunar mission plan focused on sample return and new landing technologies for the south pole region.", "metadata": {"source": "ISRO", "date": "2025-11-30"}},
    {"id": 72, "content": "Wheat production estimates reach a record despite heat stress in some regions, supported by irrigation and resilient varieties.", "metadata": {"source": "Agriculture", "date": "2025-11-29"}},
    {"id": 73, "content": "Legal challenges continue around social media restrictions and data access rules, with courts weighing security and free speech claims.", "metadata": {"source": "Legal", "date": "2025-11-28"}},
    {"id": 74, "content": "A financial inclusion program expands bank account usage with focus on direct benefit transfers and micro-insurance adoption.", "metadata": {"source": "Finance", "date": "2025-11-27"}},
    {"id": 75, "content": "Researchers demonstrate long-distance quantum entanglement across fiber, a step toward more secure communication networks.", "metadata": {"source": "Research", "date": "2025-11-26"}},
    {"id": 76, "content": "Gujarat expands electric buses and charging depots, aiming to electrify public transport and reduce urban air pollution.", "metadata": {"source": "State Govt", "date": "2025-11-25"}},
]

assert len(docs) == 77

# ----------------------------
# Models (local)
# ----------------------------
# Retriever bi-encoder (embeddings)
retriever = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
# Reranker cross-encoder
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# Precompute doc embeddings once
print("Computing document embeddings (offline)...")
DOC_EMB = retriever.encode([d["content"] for d in docs], convert_to_numpy=True, normalize_embeddings=True)
print("Embeddings ready.")

def retrieve_top_k(query: str, k: int) -> List[Dict[str, Any]]:
    q = retriever.encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    sims = DOC_EMB @ q  # cosine similarity because normalized
    idx = np.argsort(-sims)[:k]
    out = []
    for i in idx:
        sim = float(sims[i])
        score01 = (sim + 1.0) / 2.0
        out.append({
            "id": docs[int(i)]["id"],
            "score": float(max(0.0, min(score01, 1.0))),
            "content": docs[int(i)]["content"],
            "metadata": docs[int(i)]["metadata"],
        })
    out.sort(key=lambda x: x["score"], reverse=True)
    return out

def rerank_top_k(query: str, candidates: List[Dict[str, Any]], rerank_k: int) -> List[Dict[str, Any]]:
    pairs = [(query, c["content"]) for c in candidates]
    scores = reranker.predict(pairs)  # raw scores
    scores = np.array(scores, dtype=float)

    # Normalize raw reranker scores to 0..1 using sigmoid
    norm = 1.0 / (1.0 + np.exp(-scores))

    rescored = []
    for c, s in zip(candidates, norm):
        c2 = dict(c)
        c2["score"] = float(s)
        rescored.append(c2)

    rescored.sort(key=lambda x: x["score"], reverse=True)
    return rescored[:rerank_k]

class SearchRequest(BaseModel):
    query: str = Field(..., description="user's search query")
    k: int = Field(12, ge=1, le=50)
    rerank: bool = True
    rerankK: int = Field(7, ge=1, le=50)

@app.post("/search")
def search(req: SearchRequest):
    t0 = time.time()
    q = (req.query or "").strip()

    if not q:
        return {"results": [], "reranked": False, "metrics": {"latency": 0, "totalDocs": len(docs)}}

    candidates = retrieve_top_k(q, int(req.k))

    if req.rerank:
        results = rerank_top_k(q, candidates, int(req.rerankK))
        reranked_flag = True
    else:
        results = candidates[: int(req.rerankK)]
        reranked_flag = False

    latency = int((time.time() - t0) * 1000)
    return {
        "results": results,
        "reranked": reranked_flag,
        "metrics": {"latency": latency, "totalDocs": len(docs)}
    }
