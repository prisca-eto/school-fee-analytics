-- Q3. Monthly cash collected, running total and month-on-month change.
--     (window functions: SUM() OVER, LAG())
WITH monthly AS (
    SELECT
        SUBSTR(CAST(payment_date AS TEXT), 1, 7) AS month,
        SUM(amount_paid)           AS collected,
        COUNT(*)                   AS payments
    FROM payments
    WHERE date_valid = 1
    GROUP BY SUBSTR(CAST(payment_date AS TEXT), 1, 7)
)
SELECT
    month,
    payments,
    ROUND(collected / 1000000.0, 1)                                   AS collected_million_ngn,
    ROUND(SUM(collected) OVER (ORDER BY month) / 1000000.0, 1)        AS running_total_million_ngn,
    ROUND(100.0 * (collected - LAG(collected) OVER (ORDER BY month))
          / LAG(collected) OVER (ORDER BY month), 1)            AS mom_change_pct
FROM monthly
ORDER BY month;
