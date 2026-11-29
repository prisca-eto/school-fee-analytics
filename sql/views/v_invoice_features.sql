-- Behavioural features for each invoice, using ONLY information available when
-- the invoice is issued. The frame "UNBOUNDED PRECEDING AND 1 PRECEDING" means
-- "all earlier invoices of the same student, excluding this one", which is what
-- prevents target leakage. (Python computes the same features; the test-suite
-- checks that the two agree.)
CREATE VIEW v_invoice_features AS
SELECT
    i.invoice_id,
    i.student_id,
    i.term_index,
    COALESCE(COUNT(*) OVER w, 0)                         AS prior_invoices_count,
    COALESCE(SUM(i.paid_late) OVER w, 0)                 AS prior_late_count,
    COALESCE(SUM(i.paid_in_instalments) OVER w, 0)       AS prior_instalment_count,
    LAG(i.paid_late) OVER (PARTITION BY i.student_id ORDER BY i.term_index) AS last_invoice_late,
    i.amount_due * 1.0
      / LAG(i.amount_due) OVER (PARTITION BY i.student_id ORDER BY i.term_index) - 1
                                                         AS fee_change_pct
FROM invoices AS i
WINDOW w AS (PARTITION BY i.student_id ORDER BY i.term_index
             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING);
