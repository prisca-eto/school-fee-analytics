-- Q1. How much of what each school billed was actually collected, and how often
--     do invoices arrive late?   (CTE + conditional aggregation + joins)
WITH per_invoice AS (
    SELECT
        school_id,
        amount_due,
        CASE WHEN amount_paid_total > amount_due THEN amount_due
             ELSE amount_paid_total END AS collected,
        paid_late
    FROM invoices
    WHERE label_reliable = 1
)
SELECT
    s.school_name,
    s.tier,
    s.state,
    COUNT(*)                                          AS invoices,
    ROUND(SUM(p.amount_due) / 1000000.0, 1)                 AS billed_million_ngn,
    ROUND(SUM(p.collected)  / 1000000.0, 1)                 AS collected_million_ngn,
    ROUND(100.0 * SUM(p.collected) / SUM(p.amount_due), 1) AS collection_rate_pct,
    ROUND(100.0 * AVG(p.paid_late), 1)                AS late_rate_pct
FROM per_invoice AS p
JOIN schools     AS s ON s.school_id = p.school_id
GROUP BY s.school_id, s.school_name, s.tier, s.state
ORDER BY late_rate_pct DESC;
