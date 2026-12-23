# Resultados por subgrupos: MLP

Cada fila resume un subgrupo del conjunto de prueba y cada celda es la media entre las cinco semillas. El AUROC se promedia sobre las semillas en que está definido. La cobertura conforme es empírica en prueba y la garantía no es condicional al subgrupo. El CSV guarda además la prevalencia, el tamaño medio del conjunto, los conjuntos vacíos y las métricas de todos los métodos.

| Subgrupo | n | Error softmax | ECE Softmax | ECE Temperature scaling | ECE MC Dropout | ECE Deep Ensemble | AUROC Softmax | AUROC Temperature scaling | AUROC MC Dropout | AUROC Deep Ensemble | Cobertura marginal | Cobertura Mondrian |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sexo: hombre (1) | 2346 | 0,1928 | 0,0216 | 0,0237 | 0,0203 | 0,0193 | 0,6815 | 0,6815 | 0,6801 | 0,6823 | 0,8870 | 0,8986 |
| Sexo: mujer (2) | 3644 | 0,1684 | 0,0170 | 0,0167 | 0,0177 | 0,0175 | 0,6959 | 0,6959 | 0,6960 | 0,6999 | 0,8960 | 0,9045 |
| Educación: nivel 1 (posgrado) | 2188 | 0,1613 | 0,0211 | 0,0204 | 0,0207 | 0,0187 | 0,6938 | 0,6938 | 0,6934 | 0,6982 | 0,8941 | 0,9135 |
| Educación: nivel 2 (universidad) | 2772 | 0,1847 | 0,0205 | 0,0213 | 0,0213 | 0,0177 | 0,6877 | 0,6877 | 0,6876 | 0,6909 | 0,8902 | 0,9004 |
| Educación: nivel 3 (secundaria) | 945 | 0,2066 | 0,0326 | 0,0332 | 0,0288 | 0,0310 | 0,6765 | 0,6765 | 0,6747 | 0,6758 | 0,8914 | 0,8787 |
| Educación: otros (0, 4-6) | 85 | 0,0706 | 0,0699 | 0,0637 | 0,0710 | 0,0615 | 0,4882 | 0,4882 | 0,4882 | 0,4730 | 0,9365 | 0,9294 |
| Edad: < 30 años | 1949 | 0,1889 | 0,0178 | 0,0152 | 0,0192 | 0,0151 | 0,7075 | 0,7075 | 0,7076 | 0,7100 | 0,8971 | 0,8979 |
| Edad: 30-39 años | 2294 | 0,1644 | 0,0158 | 0,0182 | 0,0167 | 0,0126 | 0,7086 | 0,7086 | 0,7068 | 0,7115 | 0,8963 | 0,9153 |
| Edad: 40-49 años | 1256 | 0,1779 | 0,0407 | 0,0411 | 0,0397 | 0,0374 | 0,6491 | 0,6491 | 0,6497 | 0,6562 | 0,8838 | 0,9040 |
| Edad: ≥ 50 años | 491 | 0,1984 | 0,0396 | 0,0393 | 0,0362 | 0,0526 | 0,6418 | 0,6418 | 0,6427 | 0,6336 | 0,8782 | 0,8534 |
