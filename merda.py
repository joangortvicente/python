pop_1927=691000
pop_2017=15029231
pop_change=pop_2017-pop_1927
percentage_gr = (pop_change/pop_1927) * 100
annual_gr=percentage_gr/(2017-1927)
def population_growth(year_one, year_two, population_one, populaton_two) :
  growth_rate=(population_two-population_one)/(population_one*(year_two-year_one))*100
  return growth_rate

print(annual_gr)
set_one=population_growth(1927, 2017, pop_1927, pop_2017)
print(set_one)
