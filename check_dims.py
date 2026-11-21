from bce.model.RoBep import RoBep

a = RoBep()                       # goc
b = RoBep(use_region_gru=True)    # co BiGRU
n = lambda m: sum(p.numel() for p in m.parameters())

print(f"{'':30s} {'goc':>12s} {'BiGRU':>12s}")
print(f"{'final_node_dim':30s} {a.final_node_dim:12d} {b.final_node_dim:12d}")
print(f"{'node_classifier_input_dim':30s} {a.node_classifier_input_dim:12d} {b.node_classifier_input_dim:12d}")
print(f"{'tong tham so':30s} {n(a):12,d} {n(b):12,d}")
print(f"{'chenh lech':30s} {'':12s} {n(b)-n(a):12,d}")

assert a.final_node_dim == 769  and b.final_node_dim == 897
assert a.node_classifier_input_dim == 1538 and b.node_classifier_input_dim == 1794
print("\nkich thuoc KHOP voi so do v2")