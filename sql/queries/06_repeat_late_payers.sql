-- Q6. Students who were late in at least 3 terms ("repeat late payers"), by
--     school tier, with the outstanding balance they carry.  (HAVING, joins)
WITH repeat_students AS (
    SELECT student_id,
           SUM(paid_late)            AS late_terms,
           SUM(balance_outstanding)  AS outstanding
    FROM invoices
    WHERE label_reliable = 1
    GROUP BY student_id
    HAVING SUM(paid_late) >= 3
)
SELECT
    s.tier,
    COUNT(*)                              AS repeat_late_students,
    ROUND(AVG(r.late_terms), 2)           AS avg_late_terms,
    ROUND(SUM(r.outstanding) / 1000000.0, 1)    AS outstanding_million_ngn
FROM repeat_students AS r
JOIN students AS st ON st.student_id = r.student_id
JOIN schools  AS s  ON s.school_id   = st.school_id
GROUP BY s.tier
ORDER BY repeat_late_students DESC;
