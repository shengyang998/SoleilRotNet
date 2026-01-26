//
//  MainView.swift
//  RotationCorrection
//
//  Main container view for the app.
//

import SwiftUI

/// Main view serving as the app's root container
struct MainView: View {
    var body: some View {
        GalleryView(
            viewModel: DependencyContainer.shared.makeGalleryViewModel()
        )
    }
}

#Preview {
    MainView()
}
