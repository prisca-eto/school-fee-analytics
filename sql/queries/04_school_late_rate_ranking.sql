-- Q4. Rank schools by late-payment rate overall and within their tier.
--     (RANK() with and without PARTITION BY; NTILE for quartiles)
WITH school_rates AS (
    SELECT s.school_id, s.school_name, s.tier,
           COUNT(*)        AS invoices,
           AVG(i.paid_late) AS late_rate
    FROM invoices AS i
    JOIN schools  AS s ON s.school_id = i.school_id
    WHERE i.label_reliable = 1
    GROUP BY s.school_id, s.school_name, s.tier
)
SELECT
    school_name,
    tier,
    invoices,
    ROUND(100.0 * late_rate, 1)                                     AS late_rate_pct,
    RANK() OVER (ORDER BY late_rate DESC)                           AS rank_overall,
    RANK() OVER (PARTITION BY tier ORDER BY late_rate DESC)         AS rank_in_tier,
    NTILE(4) OVER (ORDER BY late_rate DESC)                         AS risk_quartile
FROM school_rates
ORDER BY rank_overall;
