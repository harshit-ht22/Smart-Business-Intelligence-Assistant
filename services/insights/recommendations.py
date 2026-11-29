"""Deterministic, evidence-backed qualitative recommendation engine (Phase 14)."""

from services.insights.models import EvidencePackage, RecommendationItem


class RecommendationEngine:
    """Produces grounded business actions strictly tied to verified EvidencePackage IDs.

    Never fabricates expected dollar savings, ROI guarantees, operating costs, or competitor claims.
    """

    def generate(
        self,
        intent: str,
        evidence: EvidencePackage,
        question: str = "",
    ) -> list[RecommendationItem]:
        """Generate prioritized qualitative recommendations backed by verified evidence IDs."""
        recs: list[RecommendationItem] = []
        ids = set(evidence.all_evidence_ids)
        lower_q = question.lower()

        # 1. Deep discount margin erosion pattern
        deep_disc_id = next(
            (eid for eid in ids if "Deep" in eid or "discount" in eid.lower() or eid == "db_kpi_discount"),
            None,
        )
        if deep_disc_id or "discount" in lower_q or "profit" in lower_q or intent == "BUSINESS_RECOMMENDATION":
            ev_refs = [eid for eid in [deep_disc_id, "db_kpi_margin", "inv_target_total"] if eid and eid in ids]
            if ev_refs:
                recs.append(
                    RecommendationItem(
                        category="high_discount_concentration",
                        action="Audit approval thresholds and margin guardrails on transactions carrying >20% and >40% discounts.",
                        supporting_evidence_ids=ev_refs,
                        rationale="Historical discount-band aggregations show negative observed margins inside moderate/deep discount tiers compared with positive margins on 0%-discount orders.",
                        priority="High",
                        expected_qualitative_benefit="Helps identify unnecessary margin leakage before offering deep price concessions.",
                        additional_information_needed=["Unit wholesale/COGS cost structure", "Promotional campaign & contract logs", "Competitor pricing context"],
                        limitations="Observed discount-margin association does not establish causal price elasticity.",
                    )
                )

        # 2. Loss-making sub-categories / Furniture / Tables / Products
        loss_subcat_ids = [
            eid for eid in ids
            if ("Tables" in eid or "Bookcases" in eid or "Machines" in eid or "Supplies" in eid or "loss_making" in eid)
        ][:3]
        if loss_subcat_ids or "furniture" in lower_q or "product" in lower_q:
            ev_refs = loss_subcat_ids or [eid for eid in ["inv_target_total", "db_kpi_profit"] if eid in ids]
            if ev_refs:
                recs.append(
                    RecommendationItem(
                        category="loss_making_products",
                        action="Review pricing, shipping surcharges, and SKU-level discounts for persistently unprofitable items (such as Tables, Bookcases, and flagged net-loss SKUs).",
                        supporting_evidence_ids=ev_refs[:4],
                        rationale="Verified multi-dimension SQL drill-downs isolate concentrated net losses inside specific SKUs and furniture sub-categories rather than uniform company-wide weakness.",
                        priority="High",
                        expected_qualitative_benefit="Targets SKU assortment and discounting policies toward profit recovery without cutting profitable lines.",
                        additional_information_needed=["Supplier unit costs", "Freight/shipping cost allocation", "Return/damage rates"],
                        limitations="Dataset records order-level profit without freight or fulfillment cost breakdowns.",
                    )
                )

        # 3. Regional underperformance
        reg_ids = [eid for eid in ids if "_region_" in eid or "regions" in eid][:3]
        if reg_ids and ("region" in lower_q or "central" in lower_q or "south" in lower_q or intent in ("ROOT_CAUSE_INVESTIGATION", "BUSINESS_RECOMMENDATION")):
            recs.append(
                RecommendationItem(
                    category="regional_underperformance",
                    action="Run targeted regional discount and product-mix reviews in lower-profit regions (such as Central and South) against higher-margin regions (West/East).",
                    supporting_evidence_ids=reg_ids,
                    rationale="Verified regional comparisons measure material profit and margin divergence across regions.",
                    priority="Medium",
                    expected_qualitative_benefit="Supports tailored regional pricing governance instead of blanket national promotions.",
                    additional_information_needed=["Regional warehousing/shipping costs", "Local enterprise contract terms"],
                    limitations="Regional totals reflect descriptive historical differences only.",
                )
            )

        # 4. Forecasting interpretation / planning caveat
        fc_ids = [eid for eid in ids if eid.startswith("fc_")][:3]
        if fc_ids:
            recs.append(
                RecommendationItem(
                    category="forecasting_limitations",
                    action="Use Seasonal Naive alongside LSTM as an exploratory directional benchmark for Q4 peaks rather than relying on point forecasts alone.",
                    supporting_evidence_ids=fc_ids,
                    rationale="Phase 10 2017 rolling tests show Seasonal Naive achieved lower error than LSTM on this 48-month dataset.",
                    priority="Advisory",
                    expected_qualitative_benefit="Prevents over-reliance on neural forecasts trained on only 24 monthly training points.",
                    additional_information_needed=["Up-to-date post-2017 operational sales actuals", "Calibrated uncertainty bands"],
                    limitations="Projections past December 2017 are hypothetical historical extrapolations without prediction intervals.",
                )
            )

        # 5. Historical anomaly verification
        anom_ids = [eid for eid in ids if eid.startswith("anom_") or eid.startswith("inv_cnn_")][:3]
        if anom_ids:
            recs.append(
                RecommendationItem(
                    category="historical_anomaly_investigation",
                    action="Verify flagged high-spike anomaly dates against enterprise B2B order invoices before treating them as recurring demand.",
                    supporting_evidence_ids=anom_ids,
                    rationale="Root-cause drill-downs link top daily spikes to single large institutional technology/copier/machine orders rather than broad demand shifts.",
                    priority="Medium",
                    expected_qualitative_benefit="Improves baseline demand planning by separating one-off enterprise deals from baseline run-rate.",
                    additional_information_needed=["CRM deal notes & B2B contract renewal dates"],
                    limitations="Historical anomaly flags are unverified statistical candidates and weak on sales-drop days.",
                )
            )

        # 6. Growth opportunity fallback if general analytics/KPI overview requested
        if not recs and ids:
            top_ids = [eid for eid in evidence.all_evidence_ids[:3]]
            recs.append(
                RecommendationItem(
                    category="sales_growth_opportunities",
                    action="Monitor verified high-margin categories (Technology and Office Supplies) alongside discount discipline when expanding quarterly volume.",
                    supporting_evidence_ids=top_ids,
                    rationale="Observed Superstore totals confirm profitable scaling when discount exposure remains controlled.",
                    priority="Advisory",
                    expected_qualitative_benefit="Balances top-line revenue growth with sustainable operating margins.",
                    additional_information_needed=["Forward customer retention & marketing ROI metrics"],
                    limitations="Based strictly on 2014–2017 historical transaction records.",
                )
            )

        return recs[:5]
