-- Q7. Does a student's payment history predict the next invoice?  Uses the
--     leakage-safe feature view: late rate on this invoice, grouped by how many
--     earlier invoices of the same student were late.
SELECT
    CASE WHEN f.prior_late_count >= 2 THEN '2+' ELSE CAST(f.prior_late_count AS TEXT) END
                                                  AS earlier_late_invoices,
    COUNT(*)                                      AS invoices,
    ROUND(100.0 * AVG(i.paid_late), 1)            AS late_rate_pct
FROM invoices AS i
JOIN v_invoice_features AS f ON f.invoice_id = i.invoice_id
WHERE i.label_reliable = 1 AND f.prior_invoices_count > 0
GROUP BY 1
ORDER BY 1;
