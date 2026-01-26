//
//  ImageGridItem.swift
//  RotationCorrection
//
//  Grid item component for displaying a photo thumbnail.
//

import SwiftUI

/// Grid item displaying a photo thumbnail
struct ImageGridItem: View {
    let image: UIImage?
    var aspectRatio: Double = 1.0
    
    var body: some View {
        ZStack {
            Color(.systemGray5)
            
            if let image = image {
                Image(uiImage: image)
                    .resizable()
                    .scaledToFill()
            } else {
                ProgressView()
                    .scaleEffect(0.8)
            }
        }
        .aspectRatio(1, contentMode: .fill)
        .clipped()
        .contentShape(Rectangle())
    }
}

#Preview {
    HStack(spacing: 2) {
        ImageGridItem(image: nil)
        ImageGridItem(image: UIImage(systemName: "photo"))
    }
    .frame(height: 100)
    .padding()
}
