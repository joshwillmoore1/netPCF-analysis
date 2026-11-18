import numpy as np
import spacenet as sn

def report_network_summary(G, weight='Distance',spatial_kernel_n=2,bandwidth=1):
    
    
    summary_dict = {}   
    
    # number of nodes
    summary_dict['num_nodes'] = G.number_of_nodes()
    
    # number of edges
    summary_dict['num_edges'] = G.number_of_edges()
    
    # median edge length (Distance weight)
    edge_lengths = sn.helpers.get_edge_weights(G, weight=weight)
    summary_dict['edge_length_median'] = np.median(edge_lengths)
    
    # Q25, median, Q75 of edge length
    summary_dict['edge_length_Q25'] = np.percentile(edge_lengths, 25)
    summary_dict['edge_length_Q75'] = np.percentile(edge_lengths, 75)
    
    
    # bandwidth ratio
    this_delta_min = sn.point_patterns.helpers.polynomial_kernel_bandwidth_scale(spatial_kernel_n=spatial_kernel_n,proportion_kernel_mass=0.9)*summary_dict['edge_length_median']
    summary_dict['delta_min'] = this_delta_min  
    
    summary_dict['delta_ratio'] = bandwidth/this_delta_min  
    
    
    return summary_dict