-- Q5. Is lateness concentrated in a small group of students?  (Pareto analysis)
--     Students are split into deciles by how many late invoices they have; we
--     then measure what share of ALL late invoices each decile accounts for.
WITH per_student AS (
    SELECT student_id,
           COUNT(*)        AS invoices,
           SUM(paid_late)  AS late_invoices
    FROM invoices
    WHERE label_reliable = 1
    GROUP BY student_id
),
ranked AS (
    SELECT *,
           NTILE(10) OVER (ORDER BY late_invoices DESC, student_id) AS decile
    FROM per_student
)
SELECT
    decile,
    COUNT(*)                                                         AS students,
    SUM(late_invoices)                                               AS late_invoices,
    ROUND(100.0 * SUM(late_invoices) / SUM(SUM(late_invoices)) OVER (), 1) AS pct_of_all_late,
    ROUND(100.0 * SUM(SUM(late_invoices)) OVER (ORDER BY decile)
          / SUM(SUM(late_invoices)) OVER (), 1)                      AS cumulative_pct_of_late
FROM ranked
GROUP BY decile
ORDER BY decile;
