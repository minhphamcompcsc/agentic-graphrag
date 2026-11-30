// kg_probes.cypher: the 10 probe patterns of src/quality/kg_probes.py (kgprobe-v0.1, 2026-11-30)
// Run in Neo4j Browser (http://localhost:7474), one query at a time, with an example subject.
// kg_probes.py runs the same patterns in batches (UNWIND $items AS it OPTIONAL MATCH ...);
// failures.csv of each run gives the query of every failing probe with its own values.

// ---------------------------------------------------------------
// P1. depends_direct (set): Which modules does `stock_picking_invoice_link` depend on directly?
// Expected from the source code: stock_account
// ---------------------------------------------------------------
MATCH (:Module {name: "stock_picking_invoice_link"})-[:DEPENDS_ON]->(a:Module) RETURN DISTINCT a.name AS answer ORDER BY answer;

// ---------------------------------------------------------------
// P2. depends_closure (set): Which modules must be installed for `stock_request` (direct and indirect dependencies)?
// Expected from the source code: auth_signup, barcodes, barcodes_gs1_nomenclature, base, base_setup, bus, digest, html_editor, http_routing, mail, portal, product, resource, stock, uom, web, web_editor, web_tour
// ---------------------------------------------------------------
MATCH (:Module {name: "stock_request"})-[:DEPENDS_ON*1..]->(a:Module) RETURN DISTINCT a.name AS answer ORDER BY answer;

// ---------------------------------------------------------------
// P3. model_definer (one): Which module defines the model `stock.request`?
// Expected from the source code: stock_request
// ---------------------------------------------------------------
MATCH (a:Module)-[:DEFINES]->(:Model {name: "stock.request"}) RETURN DISTINCT a.name AS answer ORDER BY answer;

// ---------------------------------------------------------------
// P4. module_defines (set): Which new models does `stock_move_location` define?
// Expected from the source code: wiz.stock.move.location, wiz.stock.move.location.line
// ---------------------------------------------------------------
MATCH (:Module {name: "stock_move_location"})-[:DEFINES]->(a:Model) RETURN DISTINCT a.name AS answer ORDER BY answer;

// ---------------------------------------------------------------
// P5. module_extends (set): Which existing models does `stock_no_negative` extend?
// Expected from the source code: product.category, product.template, stock.location, stock.quant
// ---------------------------------------------------------------
MATCH (:Module {name: "stock_no_negative"})-[:EXTENDS]->(a:Model) RETURN DISTINCT a.name AS answer ORDER BY answer;

// ---------------------------------------------------------------
// P6. model_extenders (set): Which modules extend the model `stock.quant`?
// Expected from the source code: stock_account, stock_no_negative
// ---------------------------------------------------------------
MATCH (a:Module)-[:EXTENDS]->(:Model {name: "stock.quant"}) RETURN DISTINCT a.name AS answer ORDER BY answer;

// ---------------------------------------------------------------
// P7. field_owner (one): Which module adds the field `allow_negative_stock` to `product.template`?
// Expected from the source code: stock_no_negative
// ---------------------------------------------------------------
MATCH (a:Module)-[:ADDS_FIELD]->(:Field {key: "product.template:allow_negative_stock"}) RETURN DISTINCT a.name AS answer ORDER BY answer;

// ---------------------------------------------------------------
// P8. module_model_fields (set): Which fields does `stock_picking_back2draft` add to `stock.picking`?
// Expected from the source code: none (EXTENDS only, logic change)
// ---------------------------------------------------------------
MATCH (:Module {name: "stock_picking_back2draft"})-[:ADDS_FIELD]->(a:Field {model: "stock.picking"}) RETURN DISTINCT a.name AS answer ORDER BY answer;

// ---------------------------------------------------------------
// P9. field_target (one): Which model does the field `stock.picking.invoice_ids` point to?
// Expected from the source code: account.move
// ---------------------------------------------------------------
MATCH (:Field {key: "stock.picking:invoice_ids"})-[:RELATES_TO]->(a:Model) RETURN DISTINCT a.name AS answer ORDER BY answer;

// ---------------------------------------------------------------
// P10. link_target (one): Which model can `stock.picking` reach directly through the field `invoice_ids`?
// Expected from the source code: account.move
// ---------------------------------------------------------------
MATCH (:Model {name: "stock.picking"})-[:LINKS_TO {via: "invoice_ids"}]->(a:Model) RETURN DISTINCT a.name AS answer ORDER BY answer;
