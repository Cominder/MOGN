reinitialize
bg_color white
load ref_crystal.sdf, ref_crystal
load query_crystal_oracle.sdf, query_oracle
load query_mogn_o24_pure.sdf, query_mogn_o24
load query_crippen_o3a.sdf, query_crippen_o3a
load query_pca4way.sdf, query_pca4way
show sticks
util.cbaw ref_crystal
color green, query_oracle and elem C
color magenta, query_mogn_o24 and elem C
color marine, query_crippen_o3a and elem C
color gray70, query_pca4way and elem C
disable query_pca4way
zoom all, 2
