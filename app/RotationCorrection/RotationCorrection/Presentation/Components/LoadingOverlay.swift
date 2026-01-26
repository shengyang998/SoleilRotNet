//
//  LoadingOverlay.swift
//  RotationCorrection
//
//  Loading overlay component with message.
//

import SwiftUI

/// Full-screen loading overlay
struct LoadingOverlay: View {
    let message: String
    
    var body: some View {
        ZStack {
            Color.black.opacity(0.4)
                .ignoresSafeArea()
            
            VStack(spacing: 16) {
                ProgressView()
                    .scaleEffect(1.5)
                    .tint(.white)
                
                Text(message)
                    .font(.headline)
                    .foregroundStyle(.white)
            }
            .padding(32)
            .background(.ultraThinMaterial)
            .clipShape(RoundedRectangle(cornerRadius: 16))
        }
    }
}

#Preview {
    ZStack {
        Color.blue
        LoadingOverlay(message: "Processing...")
    }
}
