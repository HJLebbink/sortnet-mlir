use super::*;
use crate::fixtures;

/// The padding key sorts after every value: the largest key for an
/// ascending sort, the smallest for a descending one, with float keys
/// compared as signed integers.
#[test]
fn the_padding_key_sorts_last() {
    for (element, order, key) in [
        (Element::U32, Order::Ascending, -1),
        (Element::U32, Order::Descending, 0),
        (Element::I8, Order::Ascending, 127),
        (Element::I8, Order::Descending, -128),
        (Element::F64, Order::Ascending, i128::from(i64::MAX)),
        (Element::F32, Order::Descending, i128::from(i32::MIN)),
    ] {
        assert_eq!(element.last_key(order), key, "{element:?} {order:?}");
    }
}

/// Every listing file the run writes is named by one listing of the catalog, and
/// [`listing_map`] holds each name. A file carries the symbol of one form of one
/// function, with the CPU feature set after the symbol, once: the aligned form,
/// the pointer form of design decision D21 and the multi form of design decision
/// D17, at every feature set that builds the function. The GPU kernels answer with
/// a PTX file instead, and no listing of the kernels stands in the map (design
/// decisions D11 and D25).
#[test]
fn the_map_holds_the_name_of_every_listing_file_the_run_writes() {
    let mut names = BTreeSet::new();
    let mut written = 0;
    let families = fixtures::cpu_families().into_iter();
    for family in families.chain([fixtures::gpus()]) {
        for function in family {
            for feature_set in function.feature_sets() {
                for form in function.forms(feature_set) {
                    let symbol = function.form_symbol(form);
                    let file = crate::generation::listing_name(&symbol, feature_set);
                    let listing = function
                        .listing(form, feature_set)
                        .expect("a form the function holds there is a listing");
                    assert_eq!(listing.stem(), file, "{file} names another listing");
                    assert_eq!(
                        listing.link_name(),
                        crate::generation::link_name(&symbol, feature_set),
                        "{file}: the symbol the listing defines",
                    );
                    written += 1;
                }
            }
        }
        for (name, listing) in listing_map(family) {
            assert_eq!(listing.stem(), name, "the map keys a listing wrongly");
            names.insert(name);
        }
    }
    assert_eq!(
        names.len(),
        written,
        "the map holds one name per listing file the run writes"
    );
}
